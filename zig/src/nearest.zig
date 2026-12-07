//! Closest center of a frame: SIMD kernels over the center table.
const std = @import("std");
const simd = @import("simd.zig");
const centers = @import("centers.zig");

pub fn Nearest(comptime T: type) type {
    return struct {
        const Vec = simd.Vec(T);
        const V = Vec.V;
        const W = Vec.len;
        const Table = centers.Table(T);
        const eps = std.math.floatEps(T);

        /// Frames that `search` takes at once.
        pub const batch = 4;
        // vectors of centers a batch takes at once: the sums have to fit the registers
        const batch_vectors = if (simd.registers == 32) 4 else 2;
        // the same for a single frame
        const single_vectors = 4;

        // sqdiff sums squared differences: squared distances. dot adds products with the scaled centers to their
        // norms: squared distances less the squared norm of the frame, cheaper and less exact.
        const Form = enum { sqdiff, dot };

        /// The closest center (the first one on ties), its value, and the second smallest value.
        pub const Hit = struct { index: usize, first: T, second: T };

        // per lane: the smallest value seen, the second smallest, and the center of the smallest
        const Smallest = struct {
            first: V = Vec.infinity,
            second: V = Vec.infinity,
            index: Vec.IndexV = @splat(0),

            inline fn add(self: *Smallest, v: V, index: Vec.IndexV) void {
                const smaller = v < self.first;
                const loser = Vec.select(smaller, self.first, v);
                self.second = Vec.select(loser < self.second, loser, self.second);
                self.first = Vec.select(smaller, v, self.first);
                self.index = Vec.select(smaller, index, self.index);
            }

            // over the lanes; center 0 if no value compared smaller, as with NaN
            inline fn hit(self: *const Smallest) Hit {
                const first = Vec.min(self.first);
                const index = Vec.min(Vec.select(self.first == Vec.splat(first), self.index, Vec.no_index));
                const winner: Vec.IndexV = @splat(index);
                const runner_up = Vec.min(Vec.select(self.index == winner, Vec.infinity, self.first));
                return .{ .index = @intCast(index), .first = first, .second = @min(Vec.min(self.second), runner_up) };
            }
        };

        // The sums of F frames at once against vectors of centers, and the smallest of them per frame.
        // fixed_dim is the dimension if it is known at compile time.
        fn Kernel(comptime form: Form, comptime F: usize, comptime fixed_dim: ?usize) type {
            return struct {
                const Frames = [F][*]const T;

                // adds coordinate d to the sums against R vectors of centers
                inline fn addCoordinate(comptime R: usize, coords: [*]const T, x: Frames, d: usize, sums: *[F][R]V) void {
                    var c: [R]V = undefined;
                    inline for (0..R) |r| c[r] = Vec.load(coords + r * W);
                    inline for (0..F) |f| {
                        const xd = Vec.splat(x[f][d]);
                        inline for (0..R) |r| switch (form) {
                            .dot => sums[f][r] = Vec.mulAdd(xd, c[r], sums[f][r]),
                            .sqdiff => {
                                const diff = xd - c[r];
                                sums[f][r] = Vec.mulAdd(diff, diff, sums[f][r]);
                            },
                        };
                    }
                }

                // the sums against the R vectors of centers from center g on
                inline fn sumsFrom(comptime R: usize, tbl: *const Table, x: Frames, g: usize) [F][R]V {
                    const coords = (if (form == .dot) tbl.scaled else tbl.coords).ptr + g;
                    var sums: [F][R]V = undefined;
                    inline for (0..R) |r| {
                        const start = if (form == .dot) Vec.load(tbl.norms.ptr + g + r * W) else Vec.zero;
                        inline for (0..F) |f| sums[f][r] = start;
                    }
                    if (fixed_dim) |dim| {
                        inline for (0..dim) |d| addCoordinate(R, coords + d * tbl.padded, x, d, &sums);
                    } else {
                        for (0..tbl.dim) |d| addCoordinate(R, coords + d * tbl.padded, x, d, &sums);
                    }
                    return sums;
                }

                // the smallest of the R vectors of centers from center g on
                inline fn group(comptime R: usize, tbl: *const Table, x: Frames, g: usize, best: *[F]Smallest) void {
                    const sums = sumsFrom(R, tbl, x, g);
                    inline for (0..R) |r| {
                        const index = Vec.indicesFrom(g + r * W);
                        inline for (0..F) |f| best[f].add(sums[f][r], index);
                    }
                }

                // the hit of each frame among all centers, R vectors of them at a time
                inline fn hits(comptime R: usize, tbl: *const Table, x: Frames) [F]Hit {
                    var best: [F]Smallest = @splat(.{});
                    var g: usize = 0;
                    while (g + R * W <= tbl.padded) : (g += R * W) group(R, tbl, x, g, &best);
                    while (g < tbl.padded) : (g += W) group(1, tbl, x, g, &best);
                    var result: [F]Hit = undefined;
                    inline for (0..F) |f| result[f] = best[f].hit();
                    return result;
                }
            };
        }

        /// The squared distances of `batch` frames to the centers g to g + Vec.len, one center per lane.
        pub inline fn squaredDistances(
            tbl: *const Table,
            comptime fixed_dim: ?usize,
            x: [batch][*]const T,
            g: usize,
        ) [batch]V {
            const sums = Kernel(.sqdiff, batch, fixed_dim).sumsFrom(1, tbl, x, g);
            var distances: [batch]V = undefined;
            inline for (0..batch) |f| distances[f] = sums[f][0];
            return distances;
        }

        inline fn exactFixed(tbl: *const Table, comptime fixed_dim: ?usize, x: [*]const T) Hit {
            return Kernel(.sqdiff, 1, fixed_dim).hits(single_vectors, tbl, .{x})[0];
        }

        /// The hit of one point in squared distances.
        pub fn exact(tbl: *const Table, x: [*]const T) Hit {
            return switch (tbl.dim) {
                inline 2, 3 => |dim| exactFixed(tbl, dim, x),
                else => exactFixed(tbl, null, x),
            };
        }

        fn searchFixed(
            tbl: *const Table,
            comptime fixed_dim: ?usize,
            frames: [*]const T,
            list: []const usize,
            assignment: [*]i32,
            second: []T,
            scratch: []T,
        ) void {
            // the kernels unroll over frames, vectors and dimensions at compile time
            @setEvalBranchQuota(10_000);
            const dim = tbl.dim;
            var p: usize = 0;
            while (p < list.len) : (p += batch) {
                // the last batch repeats the last frame
                var x: [batch][*]const T = undefined;
                var centered: [batch][*]const T = undefined;
                inline for (0..batch) |f| {
                    x[f] = frames + list[@min(p + f, list.len - 1)] * dim;
                    const c = scratch[f * dim ..][0..dim];
                    for (c, x[f], tbl.origin) |*v, xd, o| v.* = xd - o;
                    centered[f] = c.ptr;
                }
                const hits = Kernel(.dot, batch, fixed_dim).hits(batch_vectors, tbl, centered);
                inline for (0..batch) |f| if (p + f < list.len) {
                    var hit = hits[f];
                    var norm: T = 0;
                    for (centered[f][0..dim]) |v| norm += v * v;
                    // bound of the rounding error of a value of the dot form
                    const err = @as(T, @floatFromInt(dim + 8)) * eps * (2 * norm + 4 * tbl.max_norm);
                    if (hit.second - hit.first > 4 * err) {
                        hit.second = @max(hit.second + norm - err, 0);
                    } else {
                        // too close to call, or NaN
                        hit = exactFixed(tbl, fixed_dim, x[f]);
                    }
                    assignment[list[p + f]] = @intCast(hit.index);
                    second[p + f] = hit.second;
                };
            }
        }

        /// Searches the listed frames. Writes their closest centers to assignment and, in the order of the list,
        /// lower bounds of the squared distances to their second closest centers to second.
        /// scratch holds batch * dim numbers.
        pub fn search(
            tbl: *const Table,
            frames: [*]const T,
            list: []const usize,
            assignment: [*]i32,
            second: []T,
            scratch: []T,
        ) void {
            switch (tbl.dim) {
                inline 2, 3 => |dim| searchFixed(tbl, dim, frames, list, assignment, second, scratch),
                else => searchFixed(tbl, null, frames, list, assignment, second, scratch),
            }
        }
    };
}
