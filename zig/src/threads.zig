//! Runs a pass on several threads: tasks of std.Io.Threaded, the caller is worker 0.
const std = @import("std");
const mem = @import("mem.zig");
const Io = std.Io;

var threaded: Io.Threaded = undefined;
var state: std.atomic.Value(enum(u8) { none, starting, ready }) = .init(.none);

// started by the first pass with several threads; Threaded.init replaces the SIGIO and SIGPIPE handlers of the process
fn pool() Io {
    if (state.load(.acquire) != .ready) {
        if (state.cmpxchgStrong(.none, .starting, .acquire, .acquire) == null) {
            threaded = .init(mem.allocator, .{ .async_limit = .unlimited });
            state.store(.ready, .release);
        } else while (state.load(.acquire) != .ready) std.atomic.spinLoopHint();
    }
    return threaded.io();
}

const Job = *const fn (*anyopaque, usize, usize) void;

fn task(job: Job, ctx: *anyopaque, tid: usize, n: usize) void {
    job(ctx, tid, n);
}

fn runErased(n: usize, ctx: *anyopaque, job: Job) void {
    if (n == 1) return job(ctx, 0, 1);
    const io = pool();
    var group: Io.Group = .init;
    for (1..n) |tid| group.async(io, task, .{ job, ctx, tid, n });
    job(ctx, 0, n);
    group.await(io) catch {};
}

/// Calls f(ctx, tid, n) for every tid below n, each on its own thread, and returns when all are done.
pub fn run(n: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize, usize) void) void {
    const Wrap = struct {
        fn call(p: *anyopaque, tid: usize, nw: usize) void {
            f(@ptrCast(@alignCast(p)), tid, nw);
        }
    };
    runErased(n, @ptrCast(@constCast(ctx)), Wrap.call);
}

pub fn count(n_threads: c_int) usize {
    return @intCast(@max(n_threads, 1));
}

// a pass over fewer numbers than this runs on the caller: waking the threads takes longer
const small_pass = 1 << 15;

/// The number of threads for a pass over `work` numbers.
pub fn countFor(n: usize, work: usize) usize {
    return if (work < small_pass) 1 else n;
}

/// The part of 0..n that worker tid of nw takes.
pub fn range(n: usize, tid: usize, nw: usize) [2]usize {
    const size = n / nw;
    const rest = n % nw;
    const begin = tid * size + @min(tid, rest);
    return .{ begin, begin + size + @as(usize, if (tid < rest) 1 else 0) };
}
