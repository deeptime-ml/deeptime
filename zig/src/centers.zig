//! The centers in the layout the search kernels read: coordinate by coordinate, padded to whole vectors.
const std = @import("std");
const mem = @import("mem.zig");
const simd = @import("simd.zig");

pub fn Table(comptime T: type) type {
    return struct {
        const Self = @This();
        const inf = std.math.inf(T);

        dim: usize,
        k: usize,
        /// k rounded up to whole vectors
        padded: usize,
        /// coordinate d of center j at [d * padded + j], padded with inf
        coords: []T,
        /// -2 * (coordinate - origin) in the same layout, padded with 0: for the dot form
        scaled: []T,
        /// squared distance of each center to the origin, padded with inf
        norms: []T,
        max_norm: T = 0,
        /// mean of the first centers: the dot form works relative to it, which keeps the norms and their rounding small
        origin: []T,

        /// The table of the centers c (k x dim).
        pub fn init(arena: std.mem.Allocator, c: []const T, k: usize, dim: usize) !Self {
            const padded = std.mem.alignForward(usize, k, simd.Vec(T).len);
            var self: Self = .{
                .dim = dim,
                .k = k,
                .padded = padded,
                .coords = try mem.allocLines(arena, T, dim * padded),
                .scaled = try mem.allocLines(arena, T, dim * padded),
                .norms = try mem.allocLines(arena, T, padded),
                .origin = try arena.alloc(T, dim),
            };
            @memset(self.coords, inf);
            @memset(self.scaled, 0);
            @memset(self.norms, inf);
            for (self.origin, 0..) |*o, d| {
                var sum: f64 = 0;
                for (0..k) |j| sum += c[j * dim + d];
                o.* = @floatCast(sum / @as(f64, @floatFromInt(k)));
            }
            self.set(c, 0, k);
            self.finish();
            return self;
        }

        /// Writes the centers j0..j1 of c (k x dim). Call finish after the last of them.
        pub fn set(self: *Self, c: []const T, j0: usize, j1: usize) void {
            for (j0..j1) |j| {
                var norm: T = 0;
                for (c[j * self.dim ..][0..self.dim], self.origin, 0..) |v, o, d| {
                    const centered = v - o;
                    self.coords[d * self.padded + j] = v;
                    self.scaled[d * self.padded + j] = -2 * centered;
                    norm += centered * centered;
                }
                self.norms[j] = norm;
            }
        }

        pub fn finish(self: *Self) void {
            self.max_norm = 0;
            for (self.norms[0..self.k]) |norm| self.max_norm = @max(self.max_norm, norm);
        }
    };
}
