//! Runs a pass on several threads: tasks of std.Io.Threaded, the caller is worker 0.
const std = @import("std");
const Io = std.Io;

var threaded: Io.Threaded = undefined;
var state: std.atomic.Value(enum(u8) { none, starting, ready }) = .init(.none);

// started by the first pass with several threads; Threaded.init replaces the SIGIO and SIGPIPE handlers of the process
fn pool() Io {
    if (state.load(.acquire) != .ready) {
        if (state.cmpxchgStrong(.none, .starting, .acquire, .acquire) == null) {
            threaded = .init(std.heap.c_allocator, .{ .async_limit = .unlimited });
            state.store(.ready, .release);
        } else while (state.load(.acquire) != .ready) std.atomic.spinLoopHint();
    }
    return threaded.io();
}

/// Calls f(ctx, tid, n) for every tid below n, each on its own thread, and returns when all are done.
pub fn run(n: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize, usize) void) void {
    if (n == 1) return f(ctx, 0, 1);
    const io = pool();
    var group: Io.Group = .init;
    for (1..n) |tid| group.async(io, f, .{ ctx, tid, n });
    f(ctx, 0, n);
    group.await(io) catch {};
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

pub const Range = struct {
    begin: usize,
    end: usize,

    /// Splits off the first `size` indices, fewer at the end; null once none are left.
    pub fn take(self: *Range, size: usize) ?Range {
        if (self.begin == self.end) return null;
        const first: Range = .{ .begin = self.begin, .end = @min(self.begin + size, self.end) };
        self.begin = first.end;
        return first;
    }
};

/// The part of 0..n that worker tid of nw takes.
pub fn range(n: usize, tid: usize, nw: usize) Range {
    const size = n / nw;
    const rest = n % nw;
    const begin = tid * size + @min(tid, rest);
    return .{ .begin = begin, .end = begin + size + @intFromBool(tid < rest) };
}
