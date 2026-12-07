//! One Lloyd step, and the Lloyd loop with Hamerly bounds, for the Euclidean metric.
const std = @import("std");
const mem = @import("mem.zig");
const threads = @import("threads.zig");
const distance = @import("distance.zig");
const centers = @import("centers.zig");
const nearest = @import("nearest.zig");

pub const Variant = nearest.Variant;

/// A metric as a C function: kind 0 takes a frame and a center, any other kind a frame and all centers.
pub const Metric = struct {
    kind: c_int = 0,
    func: ?*const anyopaque = null,
    ctx: ?*anyopaque = null,
};

pub fn Lloyd(comptime T: type) type {
    return struct {
        const Self = @This();
        const Table = centers.Table(T);
        const Nearest = nearest.Nearest(T);
        const eps = std.math.floatEps(T);
        const line = mem.cache_line;
        const alloc = mem.allocator;
        // frames that are searched together
        const tile = 256;

        // what one thread adds up in a pass, and its scratch memory
        const Acc = struct {
            sums: []align(line) T align(line),
            counts: []align(line) u64,
            list: []align(line) u32,
            second: []align(line) T,
            row: []align(line) T,
            scratch: []align(line) T,
            cost: T = 0,
            cost64: f64 = 0,
            nsearched: u64 = 0,
        };

        // Hamerly bounds: a frame keeps its center without a search while its upper bound is below its lower bound
        const Bounds = struct {
            // distance of each frame to its center
            upper: []align(line) T = &.{},
            // lower bound of the distance of each frame to its second closest center
            lower: []align(line) T = &.{},
            // half the distance of each center to its closest other center
            half: []align(line) T = &.{},
            // how far each center moved in the last update
            movement: []align(line) T = &.{},
            // false before the first update and after a non-finite movement: every frame is searched
            valid: bool = false,
            // the centers moved since upper and lower were written
            moved: bool = false,
            // the center that moved farthest, how far it moved, and how far the next one moved
            farthest: usize = 0,
            far: T = 0,
            second_far: T = 0,

            // as in BoundedLloyd::updateBounds
            fn centersMoved(b: *Bounds, k: usize, roundoff: T) void {
                var far: usize = 0;
                var fm: T = 0;
                var sm: T = 0;
                b.valid = true;
                for (b.movement[0..k], 0..) |m0, j| {
                    if (!std.math.isFinite(m0)) b.valid = false;
                    const m = m0 * (1 + roundoff);
                    if (m > fm) {
                        sm = fm;
                        fm = m;
                        far = j;
                    } else if (m > sm) {
                        sm = m;
                    }
                }
                b.farthest = far;
                b.far = fm;
                b.second_far = sm;
                b.moved = true;
            }
        };

        X: [*]const T,
        n: usize,
        dim: usize,
        k: usize,
        nth: usize,
        assign: [*]i32,
        centers: []T,
        new_centers: []T,
        table: Table,
        accs: []Acc,
        roundoff: T,
        bounded: bool,
        bounds: Bounds = .{},
        metric: Metric = .{},

        fn init(self: *Self, X: [*]const T, n: usize, dim: usize, c0: [*]const T, k: usize, nth: usize, assign: [*]i32, bounded: bool) !void {
            self.* = .{
                .X = X,
                .n = n,
                .dim = dim,
                .k = k,
                .nth = nth,
                .assign = assign,
                .centers = try alloc.alloc(T, k * dim),
                .new_centers = try alloc.alloc(T, k * dim),
                .table = try .init(dim, k, c0),
                .accs = try alloc.alloc(Acc, nth),
                .roundoff = @as(T, @floatFromInt(dim + 8)) * eps,
                .bounded = bounded,
            };
            @memcpy(self.centers, c0[0 .. k * dim]);
            for (self.accs) |*a| {
                a.* = .{
                    .sums = try mem.allocLines(T, k * dim),
                    .counts = try mem.allocLines(u64, k),
                    .list = try mem.allocLines(u32, tile),
                    .second = try mem.allocLines(T, tile),
                    .row = try mem.allocLines(T, self.table.padded),
                    .scratch = try mem.allocLines(T, 4 * dim),
                };
            }
            if (bounded) {
                self.bounds.upper = try mem.allocLines(T, n);
                self.bounds.lower = try mem.allocLines(T, n);
                self.bounds.half = try mem.allocLines(T, k);
                self.bounds.movement = try mem.allocLines(T, k);
            }
            self.table.set(self.centers, 0, k);
            self.table.finish();
        }

        fn deinit(self: *Self) void {
            for (self.accs) |a| {
                alloc.free(a.sums);
                alloc.free(a.counts);
                alloc.free(a.list);
                alloc.free(a.second);
                alloc.free(a.row);
                alloc.free(a.scratch);
            }
            alloc.free(self.accs);
            alloc.free(self.centers);
            alloc.free(self.new_centers);
            self.table.deinit();
            if (self.bounded) {
                alloc.free(self.bounds.upper);
                alloc.free(self.bounds.lower);
                alloc.free(self.bounds.half);
                alloc.free(self.bounds.movement);
            }
        }

        // ------------------------------------------------------------------ passes: worker tid of nth

        const Pass = struct { e: *Self, v: Variant };

        inline fn frame(self: *const Self, i: usize) [*]const T {
            return self.X + i * self.dim;
        }

        inline fn center(self: *const Self, j: usize) [*]const T {
            return self.centers.ptr + j * self.dim;
        }

        fn search(self: *const Self, v: Variant, a: *Acc, list: []const u32) void {
            Nearest.search(&self.table, v, self.X, list, self.assign, a.second, a.scratch);
        }

        fn addFrame(self: *const Self, a: *Acc, i: usize, c: usize) void {
            a.counts[c] += 1;
            const x = self.frame(i);
            const s = a.sums.ptr + c * self.dim;
            for (0..self.dim) |d| s[d] += x[d];
        }

        // full search of every frame, no bounds
        fn stepPass(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const a = &self.accs[tid];
            @memset(a.sums, 0);
            @memset(a.counts, 0);
            var cost: f64 = 0;
            const r = threads.range(self.n, tid, nth);
            var t0 = r[0];
            while (t0 < r[1]) : (t0 += tile) {
                const t1 = @min(t0 + tile, r[1]);
                for (t0..t1, 0..) |i, q| a.list[q] = @intCast(i);
                self.search(p.v, a, a.list[0 .. t1 - t0]);
                for (t0..t1) |i| {
                    const c: usize = @intCast(self.assign[i]);
                    cost += distance.squared(T, self.frame(i), self.center(c), self.dim);
                    self.addFrame(a, i, c);
                }
            }
            a.cost64 = cost;
        }

        // assignment of the bounded loop: brings the bounds up to date with the last center update, then searches
        // the frames that the bounds do not settle
        fn assignPass(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const a = &self.accs[tid];
            @memset(a.sums, 0);
            @memset(a.counts, 0);
            const dim = self.dim;
            const b = &self.bounds;
            const inflated = 1 + 4 * self.roundoff;
            const deflated = 1 - self.roundoff;
            const deflated2 = 1 - 2 * eps;
            const upper = b.upper;
            const lower = b.lower;
            var cost: T = 0;
            var nsearched: u64 = 0;
            const r = threads.range(self.n, tid, nth);
            var t0 = r[0];
            while (t0 < r[1]) : (t0 += tile) {
                const t1 = @min(t0 + tile, r[1]);
                var m: usize = 0;
                for (t0..t1) |i| {
                    const c: usize = @intCast(self.assign[i]);
                    if (b.moved) {
                        upper[i] = distance.distance(T, self.frame(i), self.center(c), dim);
                        const mv = if (c == b.farthest) b.second_far else b.far;
                        lower[i] = @max(lower[i] - mv, 0) * deflated2;
                    }
                    if (!(b.valid and upper[i] * inflated < @max(b.half[c], lower[i]))) {
                        a.list[m] = @intCast(i);
                        m += 1;
                    }
                }
                self.search(p.v, a, a.list[0..m]);
                for (a.list[0..m], a.second[0..m]) |i, s| {
                    const c: usize = @intCast(self.assign[i]);
                    lower[i] = @sqrt(s) * deflated;
                    upper[i] = distance.distance(T, self.frame(i), self.center(c), dim);
                }
                nsearched += m;
                for (t0..t1) |i| {
                    cost += upper[i] * upper[i];
                    self.addFrame(a, i, @intCast(self.assign[i]));
                }
            }
            a.cost = cost;
            a.nsearched = nsearched;
        }

        // means of the assigned frames, summed in thread order; centers without frames stay
        fn mergePass(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const dim = self.dim;
            const r = threads.range(self.k, tid, nth);
            for (r[0]..r[1]) |j| {
                var cnt: u64 = 0;
                for (self.accs) |*a| cnt += a.counts[j];
                for (0..dim) |d| {
                    if (cnt == 0) {
                        self.new_centers[j * dim + d] = self.centers[j * dim + d];
                    } else {
                        var s: T = 0;
                        for (self.accs) |*a| s += a.sums[j * dim + d];
                        self.new_centers[j * dim + d] = s / @as(T, @floatFromInt(cnt));
                    }
                }
                if (self.bounded) {
                    self.bounds.movement[j] = distance.distance(T, self.new_centers.ptr + j * dim, self.center(j), dim);
                }
            }
            if (self.bounded) self.table.set(self.new_centers, r[0], r[1]);
        }

        // half the distance of each center to its closest other center
        fn halfPass(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const r = threads.range(self.k, tid, nth);
            for (r[0]..r[1]) |j| {
                const hit = Nearest.exact(&self.table, self.center(j));
                self.bounds.half[j] = @sqrt(hit.second) / 2 * (1 - self.roundoff);
            }
        }

        const PairFn = *const fn (?*anyopaque, [*]const T, [*]const T, usize) callconv(.c) T;
        const BatchFn = *const fn (?*anyopaque, [*]const T, [*]const T, usize, usize, [*]T) callconv(.c) void;

        // full search of every frame with the distances of self.metric
        fn metricPass(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const a = &self.accs[tid];
            @memset(a.sums, 0);
            @memset(a.counts, 0);
            const dim = self.dim;
            const k = self.k;
            const row = a.row.ptr;
            var cost: f64 = 0;
            const r = threads.range(self.n, tid, nth);
            for (r[0]..r[1]) |i| {
                const x = self.frame(i);
                if (self.metric.kind == 0) {
                    const f: PairFn = @ptrCast(@alignCast(self.metric.func.?));
                    for (0..k) |j| row[j] = f(self.metric.ctx, x, self.center(j), dim);
                } else {
                    const f: BatchFn = @ptrCast(@alignCast(self.metric.func.?));
                    f(self.metric.ctx, x, self.centers.ptr, k, dim, row);
                }
                var best: usize = 0;
                var lo = row[0];
                for (1..k) |j| {
                    if (row[j] < lo) {
                        lo = row[j];
                        best = j;
                    }
                }
                self.assign[i] = @intCast(best);
                cost += @as(f64, lo) * @as(f64, lo);
                self.addFrame(a, i, best);
            }
            a.cost64 = cost;
        }

        // ------------------------------------------------------------------ drivers

        /// One step from the centers c0: assignments to out_a, means of the assigned frames to out_c, cost to out_cost.
        pub fn step(nth: usize, X: [*]const T, n: usize, dim: usize, c0: [*]const T, k: usize, out_c: [*]T, out_a: [*]i32, out_cost: *f64, v: Variant, metric: Metric) c_int {
            var e: Self = undefined;
            e.init(X, n, dim, c0, k, nth, out_a, false) catch return -1;
            defer e.deinit();
            e.metric = metric;
            const pass: Pass = .{ .e = &e, .v = v };
            if (metric.func != null) threads.run(nth, &pass, metricPass) else threads.run(nth, &pass, stepPass);
            threads.run(threads.countFor(nth, k * dim * nth), &pass, mergePass);
            var cost: f64 = 0;
            for (e.accs) |*a| cost += a.cost64;
            out_cost.* = cost;
            @memcpy(out_c[0 .. k * dim], e.new_centers);
            return 0;
        }

        /// iters steps from the centers c0. Per step the cost of its centers goes to inertias; nsearched gets the
        /// number of frames searched in the first assignment and after each step.
        pub fn loop(nth: usize, X: [*]const T, n: usize, dim: usize, c0: [*]const T, k: usize, iters: usize, out_c: [*]T, out_a: [*]i32, inertias: [*]f64, nsearched: [*]u64, v: Variant) c_int {
            var e: Self = undefined;
            e.init(X, n, dim, c0, k, nth, out_a, true) catch return -1;
            defer e.deinit();
            // the first pass reads the assignment before it writes it
            @memset(out_a[0..n], 0);
            const pass: Pass = .{ .e = &e, .v = v };
            threads.run(nth, &pass, assignPass);
            nsearched[0] = e.searched();
            for (0..iters) |it| {
                threads.run(threads.countFor(nth, k * dim * nth), &pass, mergePass);
                e.table.finish();
                e.bounds.centersMoved(k, e.roundoff);
                std.mem.swap([]T, &e.centers, &e.new_centers);
                threads.run(threads.countFor(nth, k * k * dim), &pass, halfPass);
                threads.run(nth, &pass, assignPass);
                var cost: T = 0;
                for (e.accs) |*a| cost += a.cost;
                inertias[it] = cost;
                nsearched[it + 1] = e.searched();
            }
            @memcpy(out_c[0 .. k * dim], e.centers);
            return 0;
        }

        fn searched(self: *const Self) u64 {
            var s: u64 = 0;
            for (self.accs) |*a| s += a.nsearched;
            return s;
        }
    };
}
