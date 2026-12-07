//! Closest center of a frame: SIMD kernels over the center table.
const std = @import("std");
const simd = @import("simd.zig");
const centers = @import("centers.zig");

/// a: one frame, squared differences. b: four frames in the dot form, exact search when too close to call.
/// c: several frames, squared differences.
pub const Variant = enum(c_int) { a = 0, b = 1, c = 2 };
const Form = enum { sqdiff, dot };

// F frames at once against R vectors of centers
const Blocking = struct { form: Form, F: usize, R: usize };

fn blocking(comptime v: Variant) Blocking {
    return switch (v) {
        .a => .{ .form = .sqdiff, .F = 1, .R = 4 },
        .b => if (simd.registers == 32) .{ .form = .dot, .F = 4, .R = 4 } else .{ .form = .dot, .F = 4, .R = 2 },
        .c => if (simd.registers == 32) .{ .form = .sqdiff, .F = 4, .R = 4 } else .{ .form = .sqdiff, .F = 2, .R = 3 },
    };
}

/// Frames the dot form handed to the exact search.
pub var fallbacks: std.atomic.Value(u64) = .init(0);

pub fn Nearest(comptime T: type) type {
    return struct {
        const Vec = simd.Vec(T);
        const V = Vec.V;
        const W = Vec.len;
        const eps = std.math.floatEps(T);
        const inf = std.math.inf(T);
        const Table = centers.Table(T);

        /// Closest center (first on ties), its value, and the second smallest value.
        pub const Hit = struct { index: usize, first: T, second: T };

        // per lane: the smallest value seen, the second smallest, and the id that came with the smallest
        const Smallest = struct {
            first: V = Vec.infinity,
            second: V = Vec.infinity,
            // ids are floats so that one mask selects values and ids
            id: V = Vec.splat(-1),

            inline fn add(self: *Smallest, v: V, ids: V) void {
                const lt = v < self.first;
                const mx = Vec.select(lt, self.first, v);
                self.second = Vec.select(mx < self.second, mx, self.second);
                self.first = Vec.select(lt, v, self.first);
                self.id = Vec.select(lt, ids, self.id);
            }

            // over all lanes; index 0 if no value compared smaller, as with NaN
            inline fn hit(self: *const Smallest) Hit {
                const lo = Vec.min(self.first);
                const win = Vec.min(Vec.select(self.first == Vec.splat(lo), self.id, Vec.infinity));
                const s1 = Vec.min(self.second);
                const s2 = Vec.min(Vec.select(self.id == Vec.splat(win), Vec.infinity, self.first));
                return .{ .index = if (win >= 0 and win < inf) @intFromFloat(win) else 0, .first = lo, .second = @min(s1, s2) };
            }
        };

        // adds coordinate d to the sums of F frames against the R vectors of centers at base
        inline fn addDim(comptime form: Form, comptime F: usize, comptime R: usize, base: [*]const T, fr: [F][*]const T, d: usize, acc: *[F][R]V) void {
            var c: [R]V = undefined;
            inline for (0..R) |r| c[r] = Vec.load(base + r * W);
            inline for (0..F) |f| {
                const x = Vec.splat(fr[f][d]);
                inline for (0..R) |r| {
                    if (form == .dot) {
                        acc[f][r] = Vec.mulAdd(x, c[r], acc[f][r]);
                    } else {
                        const df = x - c[r];
                        acc[f][r] = Vec.mulAdd(df, df, acc[f][r]);
                    }
                }
            }
        }

        // F frames against the R vectors of centers from center g on
        inline fn group(tbl: *const Table, comptime form: Form, comptime F: usize, comptime R: usize, comptime DIM: usize, fr: [F][*]const T, g: usize, best: *[F]Smallest) void {
            const padded = tbl.padded;
            const base = if (form == .dot) tbl.scaled.ptr else tbl.coords.ptr;
            var acc: [F][R]V = undefined;
            inline for (0..F) |f| inline for (0..R) |r| {
                acc[f][r] = if (form == .dot) Vec.load(tbl.norms.ptr + g + r * W) else Vec.zero;
            };
            if (DIM != 0) {
                inline for (0..DIM) |d| addDim(form, F, R, base + d * padded + g, fr, d, &acc);
            } else {
                for (0..tbl.dim) |d| addDim(form, F, R, base + d * padded + g, fr, d, &acc);
            }
            inline for (0..R) |r| {
                const ids = Vec.iota + Vec.splat(@floatFromInt(g + r * W));
                inline for (0..F) |f| best[f].add(acc[f][r], ids);
            }
        }

        /// The hit of each of F frames. Squared differences give squared distances; the dot form leaves out the
        /// squared norm of the frame. DIM is the dimension if it is known at compile time, else 0.
        pub inline fn block(tbl: *const Table, comptime form: Form, comptime F: usize, comptime R: usize, comptime DIM: usize, fr: [F][*]const T) [F]Hit {
            var best: [F]Smallest = @splat(.{});
            var g: usize = 0;
            while (g + R * W <= tbl.padded) : (g += R * W) group(tbl, form, F, R, DIM, fr, g, &best);
            while (g < tbl.padded) : (g += W) group(tbl, form, F, 1, DIM, fr, g, &best);
            var hits: [F]Hit = undefined;
            inline for (0..F) |f| hits[f] = best[f].hit();
            return hits;
        }

        /// The hit of one point in squared distances.
        pub fn exact(tbl: *const Table, x: [*]const T) Hit {
            return switch (tbl.dim) {
                2 => block(tbl, .sqdiff, 1, 4, 2, .{x})[0],
                3 => block(tbl, .sqdiff, 1, 4, 3, .{x})[0],
                else => block(tbl, .sqdiff, 1, 4, 0, .{x})[0],
            };
        }

        fn searchList(tbl: *const Table, comptime v: Variant, comptime DIM: usize, X: [*]const T, list: []const u32, assign: [*]i32, second: []T, scratch: []T) void {
            // the kernels unroll over frames, vectors and dimensions at compile time
            @setEvalBranchQuota(10_000);
            const bl = comptime blocking(v);
            const F = bl.F;
            const dim = tbl.dim;
            var p: usize = 0;
            while (p < list.len) : (p += F) {
                var fr: [F][*]const T = undefined;
                inline for (0..F) |f| fr[f] = X + @as(usize, list[@min(p + f, list.len - 1)]) * dim;
                var frc = fr;
                if (bl.form == .dot) {
                    inline for (0..F) |f| {
                        for (0..dim) |d| scratch[f * dim + d] = fr[f][d] - tbl.origin[d];
                        frc[f] = scratch.ptr + f * dim;
                    }
                }
                const hits = block(tbl, bl.form, F, bl.R, DIM, frc);
                inline for (0..F) |f| {
                    if (p + f < list.len) {
                        var j = hits[f].index;
                        var s = hits[f].second;
                        if (bl.form == .dot) {
                            var xx: T = 0;
                            for (0..dim) |d| xx += frc[f][d] * frc[f][d];
                            const e = @as(T, @floatFromInt(dim + 8)) * eps * (2 * xx + 4 * tbl.max_norm);
                            if (!(s - hits[f].first > 4 * e)) {
                                // too close to call in the dot form, exact search
                                _ = fallbacks.fetchAdd(1, .monotonic);
                                const one = block(tbl, .sqdiff, 1, 4, DIM, .{fr[f]})[0];
                                j = one.index;
                                s = one.second;
                            } else {
                                s = @max(s + xx - e, 0);
                            }
                        }
                        assign[list[p + f]] = @intCast(j);
                        second[p + f] = s;
                    }
                }
            }
        }

        /// Searches the frames of X that list names. Writes their closest center to assign and, in the order of
        /// list, a lower bound of the squared distance to their second closest center to second.
        /// scratch holds 4 * dim numbers.
        pub fn search(tbl: *const Table, v: Variant, X: [*]const T, list: []const u32, assign: [*]i32, second: []T, scratch: []T) void {
            switch (v) {
                inline else => |vv| switch (tbl.dim) {
                    2 => searchList(tbl, vv, 2, X, list, assign, second, scratch),
                    3 => searchList(tbl, vv, 3, X, list, assign, second, scratch),
                    else => searchList(tbl, vv, 0, X, list, assign, second, scratch),
                },
            }
        }
    };
}
