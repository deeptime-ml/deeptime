//! C interface of the k-means step and loop.
const std = @import("std");
const simd = @import("simd.zig");
const threads = @import("threads.zig");
const nearest = @import("nearest.zig");
const lloyd = @import("lloyd.zig");
const Lloyd = lloyd.Lloyd;

export fn km_step_f32(n_threads: c_int, X: [*]const f32, n: usize, dim: usize, c: [*]const f32, k: usize, out_c: [*]f32, out_a: [*]i32, out_cost: *f64, v: c_int) c_int {
    return Lloyd(f32).step(threads.count(n_threads), X, n, dim, c, k, out_c, out_a, out_cost, @fromBackingInt(v), .{});
}

export fn km_step_f64(n_threads: c_int, X: [*]const f64, n: usize, dim: usize, c: [*]const f64, k: usize, out_c: [*]f64, out_a: [*]i32, out_cost: *f64, v: c_int) c_int {
    return Lloyd(f64).step(threads.count(n_threads), X, n, dim, c, k, out_c, out_a, out_cost, @fromBackingInt(v), .{});
}

export fn km_step_cb_f32(n_threads: c_int, X: [*]const f32, n: usize, dim: usize, c: [*]const f32, k: usize, out_c: [*]f32, out_a: [*]i32, out_cost: *f64, kind: c_int, f: ?*const anyopaque, ctx: ?*anyopaque) c_int {
    return Lloyd(f32).step(threads.count(n_threads), X, n, dim, c, k, out_c, out_a, out_cost, .a, .{ .kind = kind, .func = f, .ctx = ctx });
}

export fn km_step_cb_f64(n_threads: c_int, X: [*]const f64, n: usize, dim: usize, c: [*]const f64, k: usize, out_c: [*]f64, out_a: [*]i32, out_cost: *f64, kind: c_int, f: ?*const anyopaque, ctx: ?*anyopaque) c_int {
    return Lloyd(f64).step(threads.count(n_threads), X, n, dim, c, k, out_c, out_a, out_cost, .a, .{ .kind = kind, .func = f, .ctx = ctx });
}

export fn km_loop_f32(n_threads: c_int, X: [*]const f32, n: usize, dim: usize, c: [*]const f32, k: usize, iters: c_int, out_c: [*]f32, out_a: [*]i32, inertias: [*]f64, nsearched: [*]u64, v: c_int) c_int {
    return Lloyd(f32).loop(threads.count(n_threads), X, n, dim, c, k, @intCast(iters), out_c, out_a, inertias, nsearched, @fromBackingInt(v));
}

export fn km_loop_f64(n_threads: c_int, X: [*]const f64, n: usize, dim: usize, c: [*]const f64, k: usize, iters: c_int, out_c: [*]f64, out_a: [*]i32, inertias: [*]f64, nsearched: [*]u64, v: c_int) c_int {
    return Lloyd(f64).loop(threads.count(n_threads), X, n, dim, c, k, @intCast(iters), out_c, out_a, inertias, nsearched, @fromBackingInt(v));
}

/// Frames the dot form handed to the exact search since the last call.
export fn km_fallbacks() u64 {
    return nearest.fallbacks.swap(0, .monotonic);
}

export fn km_info() [*:0]const u8 {
    return std.fmt.comptimePrint("vec_bits={d} fma={} regs={d} lanes_f32={d} lanes_f64={d}", .{ simd.bits, simd.has_fma, simd.registers, simd.Vec(f32).len, simd.Vec(f64).len });
}
