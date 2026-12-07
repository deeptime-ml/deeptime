//! Memory for the k-means code.
const std = @import("std");

pub const allocator = std.heap.c_allocator;
pub const cache_line = 64;

/// Cache-line aligned and a whole number of lines long, so that buffers of different threads share no line.
pub fn allocLines(comptime E: type, n: usize) ![]align(cache_line) E {
    const per = cache_line / @sizeOf(E);
    const m = @max((n + per - 1) / per * per, per);
    return allocator.alignedAlloc(E, .fromByteUnits(cache_line), m);
}
