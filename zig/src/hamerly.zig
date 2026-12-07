//! The Lloyd loop with the bounds of Hamerly (SDM 2010): a frame is searched only if its closest center may have
//! changed, which an upper bound of the distance to its center and a lower bound of the distance to all other
//! centers decide.
const std = @import("std");
const mem = @import("mem.zig");
const threads = @import("threads.zig");
const distance = @import("distance.zig");
const lloyd = @import("lloyd.zig");
const nearest = @import("nearest.zig");

pub fn Loop(comptime T: type) type {
    return struct {
        const Self = @This();
        const Lloyd = lloyd.Lloyd(T);
        const eps = std.math.floatEps(T);

        /// Called after each step that did not meet the tolerance; true ends the loop.
        pub const Callback = *const fn (ctx: ?*anyopaque) callconv(.c) bool;
        /// converged: the last step met the tolerance, or no step was asked for.
        pub const Result = struct { iterations: usize, converged: bool };

        lloyd: Lloyd,
        /// distance of each frame to its center
        upper: []T,
        /// lower bound of the distance of each frame to its second closest center
        lower: []T,
        /// half the distance of each center to its closest other center
        half: []T,
        /// how far each center moved in the last update
        movement: []T,
        /// false after a non-finite movement: every frame is searched
        valid: bool = true,
        /// the center that moved farthest, how far it moved, and how far the next one moved
        farthest: usize = 0,
        far: T = 0,
        second_far: T = 0,
        /// relative error allowed for a computed distance
        roundoff: T,

        /// Steps from the start centers until the cost changes by at most `tolerance` relative to itself, at most
        /// max_iter times. The cost after each step goes to out_inertias, the last centers to out_centers and their
        /// assignment to out_assignment.
        pub fn run(
            in: lloyd.Input(T),
            max_iter: usize,
            tolerance: T,
            callback: ?Callback,
            ctx: ?*anyopaque,
            out_centers: [*]T,
            out_assignment: [*]i32,
            out_inertias: [*]T,
        ) lloyd.Error!Result {
            var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
            defer arena_state.deinit();
            const arena = arena_state.allocator();
            var self: Self = .{
                .lloyd = try .init(arena, in, out_assignment),
                .upper = try mem.allocLines(arena, T, in.n),
                .lower = try mem.allocLines(arena, T, in.n),
                .half = try mem.allocLines(arena, T, in.k),
                .movement = try mem.allocLines(arena, T, in.k),
                .roundoff = @as(T, @floatFromInt(in.dim + 8)) * eps,
            };
            threads.run(self.lloyd.workers.len, &self, firstAssignPass);
            var result: Result = .{ .iterations = 0, .converged = max_iter == 0 };
            var previous: T = 0;
            var stop = false;
            while (result.iterations < max_iter and !result.converged and !stop) : (result.iterations += 1) {
                const cost = self.step();
                out_inertias[result.iterations] = cost;
                const change = if (cost != 0) @abs(cost - previous) / cost else 0;
                previous = cost;
                if (change <= tolerance) result.converged = true else if (callback) |f| stop = f(ctx);
            }
            @memcpy(out_centers, self.lloyd.centers);
            return result;
        }

        // moves the centers to the means of their frames and returns the cost of the new centers
        fn step(self: *Self) T {
            const l = &self.lloyd;
            const nth = l.workers.len;
            threads.run(threads.countFor(nth, l.k * l.dim * nth), self, meanPass);
            l.table.finish();
            self.centersMoved();
            std.mem.swap([]T, &l.centers, &l.new_centers);
            threads.run(threads.countFor(nth, l.k * l.k * l.dim), self, halfPass);
            threads.run(nth, self, nextAssignPass);
            var cost: T = 0;
            for (l.workers) |*w| cost += w.cost;
            return cost;
        }

        // what the bounds need to know of the last movement
        fn centersMoved(self: *Self) void {
            self.valid = true;
            self.farthest = 0;
            self.far = 0;
            self.second_far = 0;
            for (self.movement, 0..) |exact, j| {
                if (!std.math.isFinite(exact)) self.valid = false;
                const m = exact * (1 + self.roundoff);
                if (m > self.far) {
                    self.second_far = self.far;
                    self.far = m;
                    self.farthest = j;
                } else if (m > self.second_far) {
                    self.second_far = m;
                }
            }
        }

        // ---- passes: what worker tid of nth does

        fn firstAssignPass(self: *Self, tid: usize, nth: usize) void {
            self.assignPass(tid, nth, true);
        }

        fn nextAssignPass(self: *Self, tid: usize, nth: usize) void {
            self.assignPass(tid, nth, false);
        }

        // the first one searches every frame, the next ones those that the bounds do not settle
        fn assignPass(self: *Self, tid: usize, nth: usize, comptime first: bool) void {
            const l = &self.lloyd;
            const w = &l.workers[tid];
            w.reset();
            var cost: T = 0;
            var rest = threads.range(l.n, tid, nth);
            while (rest.take(Lloyd.tile)) |t| {
                const list = if (first) w.listAll(t) else self.listUnsettled(w, t);
                l.search(w, list);
                for (list, w.second[0..list.len]) |i, second| {
                    // rounding must not make the second closest center look farther than it is
                    self.lower[i] = @sqrt(second) * (1 - self.roundoff);
                    self.upper[i] = self.distanceToCenter(i);
                }
                for (t.begin..t.end) |i| {
                    cost += self.upper[i] * self.upper[i];
                    l.add(w, i);
                }
            }
            w.cost = cost;
        }

        // brings the bounds of the frames t up to date with the last update and lists the frames they do not settle
        fn listUnsettled(self: *Self, w: *Lloyd.Worker, t: threads.Range) []const usize {
            const inflated = 1 + 4 * self.roundoff;
            var m: usize = 0;
            for (t.begin..t.end) |i| {
                const c = self.lloyd.centerOf(i);
                self.upper[i] = self.distanceToCenter(i);
                // the other centers came closer by at most the largest movement among them
                const moved = if (c == self.farthest) self.second_far else self.far;
                self.lower[i] = @max(self.lower[i] - moved, 0) * (1 - 2 * eps);
                // written such that NaN leads to a search
                if (!(self.valid and self.upper[i] * inflated < @max(self.half[c], self.lower[i]))) {
                    w.list[m] = i;
                    m += 1;
                }
            }
            return w.list[0..m];
        }

        fn distanceToCenter(self: *const Self, i: usize) T {
            const l = &self.lloyd;
            return distance.euclidean(T, l.frame(i), l.center(l.centerOf(i)));
        }

        // the new centers, how far they moved, and their table entries
        fn meanPass(self: *Self, tid: usize, nth: usize) void {
            const l = &self.lloyd;
            const r = threads.range(l.k, tid, nth);
            for (r.begin..r.end) |j| {
                l.mean(j);
                self.movement[j] = distance.euclidean(T, l.newCenter(j), l.center(j));
            }
            l.table.set(l.new_centers, r.begin, r.end);
        }

        fn halfPass(self: *Self, tid: usize, nth: usize) void {
            const l = &self.lloyd;
            const r = threads.range(l.k, tid, nth);
            for (r.begin..r.end) |j| {
                // the closest center of a center is itself
                const hit = nearest.Nearest(T).exact(&l.table, l.center(j).ptr);
                self.half[j] = @sqrt(hit.second) / 2 * (1 - self.roundoff);
            }
        }
    };
}
