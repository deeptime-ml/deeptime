//! The vector type of the target CPU and the operations the kernels use.
const std = @import("std");
const cpu = @import("builtin").cpu;

/// a * b + c is one instruction.
pub const has_fma = cpu.has(.x86, .fma) or cpu.has(.aarch64, .neon);
/// Vector registers the kernels count on.
pub const registers = if (cpu.has(.x86, .avx512f)) 32 else 16;

/// Vectors of T as wide as std suggests for the target, and of the indices that are selected along with them.
pub fn Vec(comptime T: type) type {
    return struct {
        pub const len = std.simd.suggestVectorLength(T) orelse 2;
        pub const V = @Vector(len, T);
        pub const Mask = @Vector(len, bool);
        /// As wide as T, so that one mask selects values and indices.
        pub const Index = @Int(.signed, @bitSizeOf(T));
        pub const IndexV = @Vector(len, Index);

        pub const zero: V = @splat(0);
        pub const infinity: V = @splat(std.math.inf(T));
        pub const no_index: IndexV = @splat(std.math.maxInt(Index));

        pub inline fn splat(x: T) V {
            return @splat(x);
        }

        pub inline fn load(p: [*]const T) V {
            return p[0..len].*;
        }

        /// first, first + 1, ...
        pub inline fn indicesFrom(first: usize) IndexV {
            return std.simd.iota(Index, len) + @as(IndexV, @splat(@intCast(first)));
        }

        /// a * b + c, fused where the target can.
        pub inline fn mulAdd(a: V, b: V, c: V) V {
            return if (has_fma) @mulAdd(V, a, b, c) else c + a * b;
        }

        /// Lanes of a where the mask is set, of b elsewhere.
        pub inline fn select(mask: Mask, a: anytype, b: @TypeOf(a)) @TypeOf(a) {
            return @select(@typeInfo(@TypeOf(a)).vector.child, mask, a, b);
        }

        /// Smallest lane.
        pub inline fn min(a: anytype) @typeInfo(@TypeOf(a)).vector.child {
            return @reduce(.Min, a);
        }
    };
}
