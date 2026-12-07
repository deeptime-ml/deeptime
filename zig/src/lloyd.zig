//! Lloyd's algorithm for the Euclidean metric: the assignment of frames to their closest centers, and the step
//! to the means of the assigned frames.
const std = @import("std");
const mem = @import("mem.zig");
const threads = @import("threads.zig");
const centers = @import("centers.zig");
const nearest = @import("nearest.zig");

pub const Error = error{ OutOfMemory, InvalidArgument };

/// What every entry point is given: the frames (n x dim), the centers to start from (k x dim), the threads to use.
/// The initialization, which finds such centers, reads their number only.
pub fn Input(comptime T: type) type {
    return extern struct {
        frames: [*]const T,
        n: usize,
        dim: usize,
        centers: [*]const T,
        k: usize,
        threads: c_int,
    };
}

/// Called between the steps of a run; true ends the run.
pub const Callback = *const fn (ctx: ?*anyopaque) callconv(.c) bool;

/// A metric as a C function: of a frame and a center, or of a frame and all centers at once.
pub fn Metric(comptime T: type) type {
    return struct {
        /// Returns the distance.
        pub const Pair = *const fn (ctx: ?*anyopaque, frame: [*]const T, center: [*]const T, dim: usize) callconv(.c) T;
        /// Writes the k distances to out.
        pub const Batch = *const fn (
            ctx: ?*anyopaque,
            frame: [*]const T,
            centers: [*]const T,
            k: usize,
            dim: usize,
            out: [*]T,
        ) callconv(.c) void;

        func: union(enum) { pair: Pair, batch: Batch },
        ctx: ?*anyopaque,
    };
}

pub fn Lloyd(comptime T: type) type {
    return struct {
        const Self = @This();
        const Nearest = nearest.Nearest(T);
        /// Frames that are listed and then searched together.
        pub const tile = 256;

        /// What one thread adds up in a pass, in double whatever the type of the frames, and its scratch memory.
        pub const Worker = struct {
            /// per center: sum and number of its frames
            sums: []f64,
            counts: []usize,
            /// sum of the squared distances of the frames to their centers
            cost: f64 = 0,
            /// frames to search, what the search finds of their second closest centers, and its scratch memory
            list: []usize,
            second: []T,
            scratch: []T,
            /// distances of a frame to all centers in a metric
            row: []T,

            pub fn reset(w: *Worker) void {
                @memset(w.sums, 0);
                @memset(w.counts, 0);
                w.cost = 0;
            }

            pub fn listAll(w: *Worker, r: threads.Range) []const usize {
                const list = w.list[0 .. r.end - r.begin];
                for (list, r.begin..) |*entry, i| entry.* = i;
                return list;
            }
        };

        /// n x dim
        frames: []const T,
        n: usize,
        dim: usize,
        k: usize,
        /// closest center of each frame
        assignment: []i32,
        /// k x dim
        centers: []T,
        new_centers: []T,
        table: centers.Table(T),
        workers: []Worker,
        metric: ?Metric(T) = null,

        pub fn init(arena: std.mem.Allocator, in: Input(T), assignment: [*]i32) Error!Self {
            const dim = in.dim;
            const k = in.k;
            if (k == 0 or k > std.math.maxInt(i32)) return error.InvalidArgument;
            const self: Self = .{
                .frames = in.frames[0 .. in.n * dim],
                .n = in.n,
                .dim = dim,
                .k = k,
                .assignment = assignment[0..in.n],
                .centers = try arena.dupe(T, in.centers[0 .. k * dim]),
                .new_centers = try arena.alloc(T, k * dim),
                .table = try .init(arena, in.centers[0 .. k * dim], k, dim),
                .workers = try arena.alloc(Worker, threads.count(in.threads)),
            };
            for (self.workers) |*w| w.* = .{
                .sums = try mem.allocLines(arena, f64, k * dim),
                .counts = try mem.allocLines(arena, usize, k),
                .list = try mem.allocLines(arena, usize, tile),
                .second = try mem.allocLines(arena, T, tile),
                .scratch = try mem.allocLines(arena, T, Nearest.batch * dim),
                .row = try mem.allocLines(arena, T, k),
            };
            return self;
        }

        pub fn frame(self: *const Self, i: usize) []const T {
            return self.frames[i * self.dim ..][0..self.dim];
        }

        pub fn center(self: *const Self, j: usize) []const T {
            return self.centers[j * self.dim ..][0..self.dim];
        }

        pub fn newCenter(self: *const Self, j: usize) []T {
            return self.new_centers[j * self.dim ..][0..self.dim];
        }

        /// The center of frame i.
        pub fn centerOf(self: *const Self, i: usize) usize {
            return @intCast(self.assignment[i]);
        }

        /// Assigns the listed frames to their closest centers.
        pub fn search(self: *Self, w: *Worker, list: []const usize) void {
            Nearest.search(&self.table, self.frames.ptr, list, self.assignment.ptr, w.second, w.scratch);
        }

        /// Adds frame i to the sum of its center.
        pub fn add(self: *const Self, w: *Worker, i: usize) void {
            const c = self.centerOf(i);
            w.counts[c] += 1;
            for (w.sums[c * self.dim ..][0..self.dim], self.frame(i)) |*sum, x| sum.* += x;
        }

        /// Writes the mean of the frames of center j to the new centers, summed in thread order; a center without
        /// frames stays.
        pub fn mean(self: *Self, j: usize) void {
            var count: usize = 0;
            for (self.workers) |*w| count += w.counts[j];
            if (count == 0) return @memcpy(self.newCenter(j), self.center(j));
            for (self.newCenter(j), 0..) |*coordinate, d| {
                var sum: f64 = 0;
                for (self.workers) |*w| sum += w.sums[j * self.dim + d];
                coordinate.* = @floatCast(sum / @as(f64, @floatFromInt(count)));
            }
        }

        // ---- passes: what worker tid of nth does

        fn assignPass(self: *Self, tid: usize, nth: usize) void {
            const w = &self.workers[tid];
            var rest = threads.range(self.n, tid, nth);
            while (rest.take(tile)) |t| self.search(w, w.listAll(t));
        }

        fn stepPass(self: *Self, tid: usize, nth: usize) void {
            const w = &self.workers[tid];
            w.reset();
            var rest = threads.range(self.n, tid, nth);
            while (rest.take(tile)) |t| {
                self.search(w, w.listAll(t));
                for (t.begin..t.end) |i| self.add(w, i);
            }
        }

        // the step pass with the distances of self.metric
        fn metricPass(self: *Self, tid: usize, nth: usize) void {
            const w = &self.workers[tid];
            const metric = self.metric.?;
            w.reset();
            const r = threads.range(self.n, tid, nth);
            for (r.begin..r.end) |i| {
                const x = self.frame(i).ptr;
                switch (metric.func) {
                    .pair => |f| for (w.row, 0..) |*distance, j| {
                        distance.* = f(metric.ctx, x, self.center(j).ptr, self.dim);
                    },
                    .batch => |f| f(metric.ctx, x, self.centers.ptr, self.k, self.dim, w.row.ptr),
                }
                self.assignment[i] = @intCast(std.mem.findMin(T, w.row));
                self.add(w, i);
            }
        }

        fn meanPass(self: *Self, tid: usize, nth: usize) void {
            const r = threads.range(self.k, tid, nth);
            for (r.begin..r.end) |j| self.mean(j);
        }

        // ---- entry points

        /// Writes the closest center of each frame to out_assignment.
        pub fn assign(in: Input(T), out_assignment: [*]i32) Error!void {
            var arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
            defer arena.deinit();
            var self: Self = try .init(arena.allocator(), in, out_assignment);
            threads.run(self.workers.len, &self, assignPass);
        }

        /// One step: the assignment, and the means of the assigned frames to out_centers. With a metric, the
        /// closest center is the one of the smallest distance in that metric.
        pub fn step(in: Input(T), out_centers: [*]T, out_assignment: [*]i32, metric: ?Metric(T)) Error!void {
            var arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
            defer arena.deinit();
            var self: Self = try .init(arena.allocator(), in, out_assignment);
            self.metric = metric;
            const nth = self.workers.len;
            if (metric == null) threads.run(nth, &self, stepPass) else threads.run(nth, &self, metricPass);
            threads.run(threads.countFor(nth, self.k * self.dim * nth), &self, meanPass);
            @memcpy(out_centers, self.new_centers);
        }
    };
}
