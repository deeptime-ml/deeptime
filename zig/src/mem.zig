//! Memory for the buffers of the k-means code.
const std = @import("std");

/// n elements that share no cache line with another buffer, such as the one of another thread.
pub fn allocLines(arena: std.mem.Allocator, comptime E: type, n: usize) ![]align(std.atomic.cache_line) E {
    const whole_lines = std.mem.alignForward(usize, n, std.atomic.cache_line / @sizeOf(E));
    return (try arena.alignedAlloc(E, .fromByteUnits(std.atomic.cache_line), whole_lines))[0..n];
}
