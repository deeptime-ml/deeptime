//! Euclidean distance of two points, as the cost and the bounds use it.

/// Squared distance: differences and squares in T, summed in f64 (in four partial sums from 8 dimensions on).
pub fn squared(comptime T: type, x: [*]const T, y: [*]const T, dim: usize) f64 {
    var d: usize = 0;
    var sum: f64 = 0;
    if (dim >= 8) {
        var acc: @Vector(4, f64) = @splat(0);
        while (d + 4 <= dim) : (d += 4) {
            const xv: @Vector(4, T) = x[d..][0..4].*;
            const yv: @Vector(4, T) = y[d..][0..4].*;
            const df = xv - yv;
            const sq = df * df;
            acc += @as(@Vector(4, f64), @floatCast(sq));
        }
        sum = @reduce(.Add, acc);
    }
    while (d < dim) : (d += 1) {
        const df = x[d] - y[d];
        const sq = df * df;
        sum += @as(f64, sq);
    }
    return sum;
}

pub fn distance(comptime T: type, x: [*]const T, y: [*]const T, dim: usize) T {
    return @sqrt(@as(T, @floatCast(squared(T, x, y, dim))));
}
