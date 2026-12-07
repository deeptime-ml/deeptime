//! k-means++ (Arthur and Vassilvitskii, 2007) in its greedy form: each center is the best of a few frames, which
//! are drawn with a probability proportional to their squared distance to the closest center so far.
const std = @import("std");
const mem = @import("mem.zig");
const simd = @import("simd.zig");
const threads = @import("threads.zig");
const centers = @import("centers.zig");
const lloyd = @import("lloyd.zig");
const nearest = @import("nearest.zig");

pub fn Init(comptime T: type) type {
    return struct {
        const Self = @This();
        const Vec = simd.Vec(T);
        const Nearest = nearest.Nearest(T);
        const batch = Nearest.batch;
        /// Frames whose sums are kept. Sums over all frames add these up in order, whatever the number of threads.
        const tile = lloyd.Lloyd(T).tile;

        /// n x dim
        frames: []const T,
        n: usize,
        dim: usize,
        threads: usize,
        /// squared distance of each frame to its closest center so far
        closest: []T,
        /// the candidates for the next center
        table: centers.Table(T),
        /// the candidate that becomes the center
        best: usize = 0,
        /// per tile and candidate: what closest would sum up to with the candidate as a center
        potentials: []f64,
        /// per tile: the sum of closest up to its last frame
        cumulative: []f64,

        /// Picks k of the frames and writes them to out_centers. The callback is called after each one.
        pub fn run(
            in: lloyd.Input(T),
            seed: u64,
            callback: ?lloyd.Callback,
            ctx: ?*anyopaque,
            out_centers: [*]T,
        ) lloyd.Error!void {
            const n = in.n;
            const dim = in.dim;
            if (in.k == 0 or in.k > n) return error.InvalidArgument;
            var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
            defer arena_state.deinit();
            const arena = arena_state.allocator();
            // as many candidates as scikit-learn takes
            const trials = 2 + @as(usize, @intFromFloat(@log(@as(f64, @floatFromInt(in.k)))));
            const tiles = std.math.divCeil(usize, n, tile) catch unreachable;
            const candidates = try arena.alloc(T, trials * dim);
            const drawn = try arena.alloc(usize, trials);
            const totals = try arena.alloc(f64, trials);
            @memset(candidates, 0);
            var self: Self = .{
                .frames = in.frames[0 .. n * dim],
                .n = n,
                .dim = dim,
                .threads = threads.countFor(threads.count(in.threads), n * dim),
                .closest = try mem.allocLines(arena, T, n),
                .table = try .init(arena, candidates, trials, dim),
                .potentials = undefined,
                .cumulative = try arena.alloc(f64, tiles),
            };
            const padded = self.table.padded;
            self.potentials = try arena.alloc(f64, tiles * padded);
            @memset(self.closest, std.math.inf(T));
            var prng: std.Random.DefaultPrng = .init(seed);
            const random = prng.random();
            for (0..in.k) |c| {
                // the first center is any frame
                const count = if (c == 0) 1 else trials;
                for (drawn[0..count], 0..) |*i, t| {
                    i.* = if (c == 0) random.uintLessThan(usize, n) else self.draw(random);
                    @memcpy(candidates[t * dim ..][0..dim], self.frame(i.*));
                }
                self.table.set(candidates, 0, count);
                self.best = 0;
                if (count > 1) {
                    threads.run(self.threads, &self, potentialPass);
                    @memset(totals, 0);
                    for (0..tiles) |t| {
                        for (totals, self.potentials[t * padded ..][0..trials]) |*total, p| total.* += p;
                    }
                    self.best = std.mem.findMin(f64, totals);
                }
                threads.run(self.threads, &self, updatePass);
                for (1..tiles) |t| self.cumulative[t] += self.cumulative[t - 1];
                @memcpy(out_centers[c * dim ..][0..dim], self.frame(drawn[self.best]));
                if (callback) |f| if (f(ctx)) return;
            }
        }

        fn frame(self: *const Self, i: usize) []const T {
            return self.frames[i * self.dim ..][0..self.dim];
        }

        fn framesOf(self: *const Self, t: usize) threads.Range {
            return .{ .begin = t * tile, .end = @min(self.n, (t + 1) * tile) };
        }

        // the frames b as the kernel takes them: the last batch repeats the last frame
        inline fn pointers(self: *const Self, b: threads.Range) [batch][*]const T {
            var x: [batch][*]const T = undefined;
            inline for (0..batch) |f| x[f] = self.frame(@min(b.begin + f, b.end - 1)).ptr;
            return x;
        }

        // A frame, with a probability proportional to its value in closest: the first one at which the sum of
        // closest passes a random part of the whole sum. Any frame if the sum is zero or not finite.
        fn draw(self: *const Self, random: std.Random) usize {
            const tiles = self.cumulative.len;
            const total = self.cumulative[tiles - 1];
            if (!(total > 0 and std.math.isFinite(total))) return random.uintLessThan(usize, self.n);
            const part = total * random.float(f64);
            const t = @min(std.sort.upperBound(f64, self.cumulative, part, order), tiles - 1);
            const within = part - (if (t == 0) 0 else self.cumulative[t - 1]);
            const range = self.framesOf(t);
            var sum: f64 = 0;
            for (range.begin..range.end) |i| {
                sum += self.closest[i];
                if (sum > within) return i;
            }
            // rounding only
            return range.end - 1;
        }

        fn order(part: f64, sum: f64) std.math.Order {
            return std.math.order(part, sum);
        }

        // ---- passes: what worker tid of nth does, with the dimension known at compile time where it pays off

        fn potentialPass(self: *Self, tid: usize, nth: usize) void {
            switch (self.dim) {
                inline 2, 3 => |dim| self.addPotentials(dim, tid, nth),
                else => self.addPotentials(null, tid, nth),
            }
        }

        fn updatePass(self: *Self, tid: usize, nth: usize) void {
            switch (self.dim) {
                inline 2, 3 => |dim| self.update(dim, tid, nth),
                else => self.update(null, tid, nth),
            }
        }

        // per tile and candidate: the sum of the squared distances to the candidate, none larger than closest
        fn addPotentials(self: *Self, comptime fixed_dim: ?usize, tid: usize, nth: usize) void {
            @setEvalBranchQuota(10_000);
            const padded = self.table.padded;
            const tiles = threads.range(self.cumulative.len, tid, nth);
            for (tiles.begin..tiles.end) |t| {
                var g: usize = 0;
                while (g < padded) : (g += Vec.len) {
                    var sums = Vec.zero;
                    var rest = self.framesOf(t);
                    while (rest.take(batch)) |b| {
                        const distances = Nearest.squaredDistances(&self.table, fixed_dim, self.pointers(b), g);
                        inline for (0..batch) |f| if (b.begin + f < b.end) {
                            sums += @min(distances[f], Vec.splat(self.closest[b.begin + f]));
                        };
                    }
                    const of_tile: [Vec.len]T = sums;
                    for (self.potentials[t * padded + g ..][0..Vec.len], of_tile) |*p, s| p.* = s;
                }
            }
        }

        // closest with the best candidate as a center, and its sum per tile
        fn update(self: *Self, comptime fixed_dim: ?usize, tid: usize, nth: usize) void {
            @setEvalBranchQuota(10_000);
            const lane = self.best % Vec.len;
            const tiles = threads.range(self.cumulative.len, tid, nth);
            for (tiles.begin..tiles.end) |t| {
                var sum: f64 = 0;
                var rest = self.framesOf(t);
                while (rest.take(batch)) |b| {
                    const g = self.best - lane;
                    const distances = Nearest.squaredDistances(&self.table, fixed_dim, self.pointers(b), g);
                    inline for (0..batch) |f| if (b.begin + f < b.end) {
                        const i = b.begin + f;
                        const to_best: [Vec.len]T = distances[f];
                        self.closest[i] = @min(self.closest[i], to_best[lane]);
                        sum += self.closest[i];
                    };
                }
                self.cumulative[t] = sum;
            }
        }
    };
}
