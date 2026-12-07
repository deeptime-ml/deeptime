//! The centers in the layout the search kernels read.
const std = @import("std");
const mem = @import("mem.zig");
const simd = @import("simd.zig");

pub fn Table(comptime T: type) type {
    return struct {
        const Self = @This();
        const inf = std.math.inf(T);
        const line = mem.cache_line;

        dim: usize,
        k: usize,
        /// k rounded up to whole vectors
        padded: usize,
        /// coordinate d of center j at [d * padded + j], padded with inf
        coords: []align(line) T,
        /// -2 * (coordinate - origin) in the same layout, padded with 0: for the dot form
        scaled: []align(line) T,
        /// squared distance of each center to the origin, padded with inf
        norms: []align(line) T,
        max_norm: T = 0,
        /// mean of the start centers: the dot form works relative to it, which keeps the norms and their rounding small
        origin: []T,

        pub fn init(dim: usize, k: usize, start: [*]const T) !Self {
            const W = simd.Vec(T).len;
            const padded = (k + W - 1) / W * W;
            const self: Self = .{
                .dim = dim,
                .k = k,
                .padded = padded,
                .coords = try mem.allocLines(T, dim * padded),
                .scaled = try mem.allocLines(T, dim * padded),
                .norms = try mem.allocLines(T, padded),
                .origin = try mem.allocator.alloc(T, dim),
            };
            for (0..dim) |d| {
                var m: f64 = 0;
                for (0..k) |j| m += start[j * dim + d];
                self.origin[d] = @floatCast(m / @as(f64, @floatFromInt(k)));
            }
            return self;
        }

        pub fn deinit(self: *Self) void {
            mem.allocator.free(self.coords);
            mem.allocator.free(self.scaled);
            mem.allocator.free(self.norms);
            mem.allocator.free(self.origin);
        }

        /// Writes the centers j0..j1 of c (k x dim).
        pub fn set(self: *Self, c: []const T, j0: usize, j1: usize) void {
            const padded = self.padded;
            for (j0..j1) |j| {
                var nn: T = 0;
                for (0..self.dim) |d| {
                    const v = c[j * self.dim + d];
                    const vc = v - self.origin[d];
                    self.coords[d * padded + j] = v;
                    self.scaled[d * padded + j] = -2 * vc;
                    nn += vc * vc;
                }
                self.norms[j] = nn;
            }
        }

        /// Fills the padding and max_norm, once all centers are set.
        pub fn finish(self: *Self) void {
            const padded = self.padded;
            for (self.k..padded) |j| {
                for (0..self.dim) |d| {
                    self.coords[d * padded + j] = inf;
                    self.scaled[d * padded + j] = 0;
                }
                self.norms[j] = inf;
            }
            var m: T = 0;
            for (self.norms[0..self.k]) |v| m = @max(m, v);
            self.max_norm = m;
        }
    };
}
