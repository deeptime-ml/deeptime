//! The vector type of the target CPU and the operations the kernels use.
const std = @import("std");
const builtin = @import("builtin");

const cpu = builtin.cpu;
pub const has_fma = cpu.has(.x86, .fma);
const has_avx512 = cpu.has(.x86, .avx512f);
// x86_64_v4 carries prefer_256_bit; -mcpu=x86_64_v4-prefer_256_bit selects 512-bit vectors
pub const bits: comptime_int = if (has_avx512 and !cpu.has(.x86, .prefer_256_bit)) 512 else if (cpu.has(.x86, .avx2)) 256 else 128;
pub const registers: comptime_int = if (has_avx512) 32 else 16;

/// Operations on vectors of T as wide as the target allows.
pub fn Vec(comptime T: type) type {
    return struct {
        pub const len = bits / @bitSizeOf(T);
        pub const V = @Vector(len, T);
        pub const Mask = @Vector(len, bool);
        pub const zero: V = @splat(0);
        pub const infinity: V = @splat(std.math.inf(T));
        /// 0, 1, 2, ...
        pub const iota: V = std.simd.iota(T, len);

        pub inline fn splat(x: T) V {
            return @splat(x);
        }

        pub inline fn load(p: [*]const T) V {
            return p[0..len].*;
        }

        /// a * b + c, fused where the target can.
        pub inline fn mulAdd(a: V, b: V, c: V) V {
            return if (has_fma) @mulAdd(V, a, b, c) else c + a * b;
        }

        /// Smallest lane.
        pub inline fn min(a: V) T {
            return @reduce(.Min, a);
        }

        /// Lanes of a where the mask is set, of b elsewhere.
        pub inline fn select(mask: Mask, a: V, b: V) V {
            return @select(T, mask, a, b);
        }
    };
}
