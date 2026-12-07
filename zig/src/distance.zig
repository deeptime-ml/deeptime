//! Euclidean distance of two points, as the bounds and the cost use it.

/// Differences and squares in T, summed in f64: from 8 dimensions on in four partial sums, as the C++ code does it
/// once vectorised.
pub fn euclidean(comptime T: type, x: []const T, y: []const T) T {
    var sum: f64 = 0;
    var d: usize = 0;
    if (x.len >= 8) {
        var parts: @Vector(4, f64) = @splat(0);
        while (d + 4 <= x.len) : (d += 4) {
            const diff = @as(@Vector(4, T), x[d..][0..4].*) - @as(@Vector(4, T), y[d..][0..4].*);
            parts += @as(@Vector(4, f64), @floatCast(diff * diff));
        }
        sum = @reduce(.Add, parts);
    }
    for (x[d..], y[d..]) |xd, yd| {
        const diff = xd - yd;
        sum += diff * diff;
    }
    return @sqrt(@as(T, @floatCast(sum)));
}
