//! C interface of the k-means: km_<function>_<f32|f64>, and what the loader asks.
const std = @import("std");
const builtin = @import("builtin");
const simd = @import("simd.zig");
const lloyd = @import("lloyd.zig");
const hamerly = @import("hamerly.zig");
const kmeanspp = @import("kmeanspp.zig");

fn status(result: lloyd.Error!void) c_int {
    result catch |e| return switch (e) {
        error.OutOfMemory => -1,
        error.InvalidArgument => -2,
    };
    return 0;
}

// the functions return 0, or what `status` makes of an error
fn Api(comptime T: type) type {
    return struct {
        const Input = lloyd.Input(T);
        const Lloyd = lloyd.Lloyd(T);
        const Loop = hamerly.Loop(T);
        const Metric = lloyd.Metric(T);
        const Init = kmeanspp.Init(T);

        fn initCenters(
            in: *const Input,
            seed: u64,
            callback: ?lloyd.Callback,
            ctx: ?*anyopaque,
            out_centers: [*]T,
        ) callconv(.c) c_int {
            return status(Init.run(in.*, seed, callback, ctx, out_centers));
        }

        fn assign(in: *const Input, out_assignment: [*]i32) callconv(.c) c_int {
            return status(Lloyd.assign(in.*, out_assignment));
        }

        fn step(in: *const Input, out_centers: [*]T, out_assignment: [*]i32) callconv(.c) c_int {
            return status(Lloyd.step(in.*, out_centers, out_assignment, null));
        }

        fn stepPair(
            in: *const Input,
            out_centers: [*]T,
            out_assignment: [*]i32,
            metric: Metric.Pair,
            ctx: ?*anyopaque,
        ) callconv(.c) c_int {
            return status(Lloyd.step(in.*, out_centers, out_assignment, .{ .func = .{ .pair = metric }, .ctx = ctx }));
        }

        fn stepBatch(
            in: *const Input,
            out_centers: [*]T,
            out_assignment: [*]i32,
            metric: Metric.Batch,
            ctx: ?*anyopaque,
        ) callconv(.c) c_int {
            return status(Lloyd.step(in.*, out_centers, out_assignment, .{ .func = .{ .batch = metric }, .ctx = ctx }));
        }

        /// Returns 1 instead of 0 if the last step did not meet the tolerance. out_inertias holds max_iter numbers.
        fn loop(
            in: *const Input,
            max_iter: c_int,
            tolerance: T,
            callback: ?lloyd.Callback,
            ctx: ?*anyopaque,
            out_centers: [*]T,
            out_assignment: [*]i32,
            out_inertias: [*]T,
            out_iterations: *c_int,
        ) callconv(.c) c_int {
            const steps: usize = @intCast(@max(max_iter, 0));
            const run = Loop.run(in.*, steps, tolerance, callback, ctx, out_centers, out_assignment, out_inertias);
            const result = run catch |e| return status(e);
            out_iterations.* = @intCast(result.iterations);
            return @intFromBool(!result.converged);
        }
    };
}

comptime {
    for (.{ f32, f64 }) |T| {
        const suffix = "_" ++ @typeName(T);
        @export(&Api(T).initCenters, .{ .name = "km_init_centers" ++ suffix });
        @export(&Api(T).assign, .{ .name = "km_assign" ++ suffix });
        @export(&Api(T).step, .{ .name = "km_step" ++ suffix });
        @export(&Api(T).stepPair, .{ .name = "km_step_pair" ++ suffix });
        @export(&Api(T).stepBatch, .{ .name = "km_step_batch" ++ suffix });
        @export(&Api(T).loop, .{ .name = "km_loop" ++ suffix });
    }
}

/// What this build was compiled for.
export fn km_info() [*:0]const u8 {
    const format = "{s}: {d}-bit vectors, fused multiply-add {}";
    return std.fmt.comptimePrint(format, .{ builtin.cpu.model.name, 32 * simd.Vec(f32).len, simd.has_fma });
}

/// The build that suits the CPU this runs on: the highest x86-64 level that has one, else "baseline".
/// To be asked of the baseline build: the others may not run here.
export fn km_best_build() [*:0]const u8 {
    if (builtin.cpu.arch != .x86_64) return "baseline";
    // with the operating system and the ABI given, std looks up nothing but the CPU
    const query: std.Target.Query = .{ .cpu_model = .native, .os_tag = builtin.os.tag, .abi = builtin.abi };
    var threaded: std.Io.Threaded = .init_single_threaded;
    const cpu = (std.zig.system.resolveTargetQuery(threaded.io(), query) catch return "baseline").cpu;
    const v3 = cpu.hasAll(.x86, &.{ .avx2, .bmi, .bmi2, .f16c, .fma, .lzcnt, .movbe });
    const v4 = cpu.hasAll(.x86, &.{ .avx512f, .avx512bw, .avx512cd, .avx512dq, .avx512vl });
    return if (v3 and v4) "x86_64_v4" else if (v3) "x86_64_v3" else "baseline";
}
