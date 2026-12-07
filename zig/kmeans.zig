// Prototype: Euclidean k-means step and Hamerly-bounded Lloyd loop with a C ABI, for ctypes.
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

const line = 64;
const cpu = builtin.cpu;
const has_fma = cpu.has(.x86, .fma);
const has_avx512 = cpu.has(.x86, .avx512f);
// x86_64_v4 carries prefer_256_bit; -mcpu=x86_64_v4-prefer_256_bit selects 512-bit vectors
const vec_bits: comptime_int = if (has_avx512 and !cpu.has(.x86, .prefer_256_bit)) 512 else if (cpu.has(.x86, .avx2)) 256 else 128;
const n_vregs: comptime_int = if (has_avx512) 32 else 16;
const alloc = std.heap.c_allocator;
const spin_limit: u32 = 1 << 15;

fn lanes(comptime T: type) comptime_int {
    return vec_bits / @bitSizeOf(T);
}

// ---------------------------------------------------------------------------------------------------------------
// persistent thread pool: the caller is worker 0, workers 1..n-1 wait on a generation counter

const JobFn = *const fn (*anyopaque, usize, usize) void;

const Pool = struct {
    gen: std.atomic.Value(u32) align(line) = .init(0),
    sleepers: std.atomic.Value(u32) align(line) = .init(0),
    pending: std.atomic.Value(u32) align(line) = .init(0),
    master_sleeps: std.atomic.Value(u32) align(line) = .init(0),
    func: JobFn align(line) = undefined,
    ctx: *anyopaque = undefined,
    stop: bool = false,
    n: usize,
    threads: []std.Thread = &.{},
};

const futex_wait: linux.FUTEX_OP = .{ .cmd = .WAIT, .private = true };
const futex_wake: linux.FUTEX_OP = .{ .cmd = .WAKE, .private = true };

fn worker(pool: *Pool, tid: usize) void {
    var seen: u32 = 0;
    while (true) {
        var spins: u32 = 0;
        while (pool.gen.load(.acquire) == seen) {
            if (spins < spin_limit) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                _ = pool.sleepers.fetchAdd(1, .seq_cst);
                _ = linux.futex_4arg(&pool.gen.raw, futex_wait, seen, null);
                _ = pool.sleepers.fetchSub(1, .seq_cst);
            }
        }
        seen = pool.gen.load(.acquire);
        if (pool.stop) return;
        pool.func(pool.ctx, tid, pool.n);
        if (pool.pending.fetchSub(1, .seq_cst) == 1 and pool.master_sleeps.load(.seq_cst) != 0) {
            _ = linux.futex_3arg(&pool.pending.raw, futex_wake, 1);
        }
    }
}

fn runRaw(pool: *Pool, ctx: *anyopaque, func: JobFn) void {
    if (pool.n == 1) return func(ctx, 0, 1);
    pool.func = func;
    pool.ctx = ctx;
    pool.pending.store(@intCast(pool.n - 1), .monotonic);
    _ = pool.gen.fetchAdd(1, .seq_cst);
    if (pool.sleepers.load(.seq_cst) != 0) _ = linux.futex_3arg(&pool.gen.raw, futex_wake, std.math.maxInt(i32));
    func(ctx, 0, pool.n);
    var spins: u32 = 0;
    while (true) {
        if (pool.pending.load(.acquire) == 0) break;
        if (spins < spin_limit) {
            std.atomic.spinLoopHint();
            spins += 1;
        } else {
            pool.master_sleeps.store(1, .seq_cst);
            const p = pool.pending.load(.seq_cst);
            if (p != 0) _ = linux.futex_4arg(&pool.pending.raw, futex_wait, p, null);
            pool.master_sleeps.store(0, .seq_cst);
        }
    }
}

fn run(pool: *Pool, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize, usize) void) void {
    const Wrap = struct {
        fn call(p: *anyopaque, tid: usize, n: usize) void {
            f(@ptrCast(@alignCast(p)), tid, n);
        }
    };
    runRaw(pool, @ptrCast(@constCast(ctx)), Wrap.call);
}

export fn km_pool_new(n_threads: c_int) ?*anyopaque {
    const n: usize = @intCast(@max(n_threads, 1));
    const pool = alloc.create(Pool) catch return null;
    pool.* = .{ .n = n };
    pool.threads = alloc.alloc(std.Thread, n - 1) catch return null;
    for (pool.threads, 1..) |*t, tid| {
        t.* = std.Thread.spawn(.{ .stack_size = 1 << 20 }, worker, .{ pool, tid }) catch return null;
    }
    return pool;
}

export fn km_pool_free(p: ?*anyopaque) void {
    const pool: *Pool = @ptrCast(@alignCast(p orelse return));
    pool.stop = true;
    _ = pool.gen.fetchAdd(1, .seq_cst);
    _ = linux.futex_3arg(&pool.gen.raw, futex_wake, std.math.maxInt(i32));
    for (pool.threads) |t| t.join();
    alloc.free(pool.threads);
    alloc.destroy(pool);
}

fn threadRange(n: usize, tid: usize, nw: usize) [2]usize {
    const size = n / nw;
    const rest = n % nw;
    const begin = tid * size + @min(tid, rest);
    return .{ begin, begin + size + @as(usize, if (tid < rest) 1 else 0) };
}

// cache-line aligned allocation, length rounded up to whole lines
fn allocLines(comptime E: type, n: usize) ![]align(line) E {
    const per = line / @sizeOf(E);
    const m = @max((n + per - 1) / per * per, per);
    return alloc.alignedAlloc(E, .fromByteUnits(line), m);
}

// ---------------------------------------------------------------------------------------------------------------

pub const Variant = enum(c_int) { a = 0, b = 1, c = 2 };
const Form = enum { sqdiff, dot };

const Blocking = struct { form: Form, F: usize, R: usize };

fn blocking(comptime v: Variant) Blocking {
    return switch (v) {
        .a => .{ .form = .sqdiff, .F = 1, .R = 4 },
        .b => if (n_vregs == 32) .{ .form = .dot, .F = 4, .R = 4 } else .{ .form = .dot, .F = 4, .R = 2 },
        .c => if (n_vregs == 32) .{ .form = .sqdiff, .F = 4, .R = 4 } else .{ .form = .sqdiff, .F = 2, .R = 3 },
    };
}

// Metric::compute of the C++: differences and squares in T, sum in double, sqrt in T
fn exactSq(comptime T: type, x: [*]const T, y: [*]const T, dim: usize) f64 {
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

fn exactDist(comptime T: type, x: [*]const T, y: [*]const T, dim: usize) T {
    return @sqrt(@as(T, @floatCast(exactSq(T, x, y, dim))));
}

fn Engine(comptime T: type) type {
    return struct {
        const Self = @This();
        const W = lanes(T);
        const V = @Vector(W, T);
        const eps = std.math.floatEps(T);
        const inf = std.math.inf(T);
        const tile = 256;
        const lane_ids: V = std.simd.iota(T, W);

        const Acc = struct {
            sums: []align(line) T align(line),
            counts: []align(line) u64,
            list: []align(line) u32,
            second: []align(line) T,
            row: []align(line) T,
            xc: []align(line) T,
            cost: T = 0,
            cost64: f64 = 0,
            nsearched: u64 = 0,
        };

        X: [*]const T,
        n: usize,
        dim: usize,
        k: usize,
        kp: usize,
        nth: usize,
        assign: [*]i32,
        centers: []T,
        newc: []T,
        ct: []align(line) T,
        ctd: []align(line) T,
        cc: []align(line) T,
        ccmax: T = 0,
        mu: []T,
        upper: []align(line) T = &.{},
        lower: []align(line) T = &.{},
        half: []align(line) T = &.{},
        movement: []align(line) T = &.{},
        accs: []Acc,
        roundoff: T,
        valid: bool = false,
        do_update: bool = false,
        farthest: usize = 0,
        mv_far: T = 0,
        mv_second: T = 0,
        with_movement: bool = false,
        cb_kind: c_int = 0,
        cb_fn: ?*const anyopaque = null,
        cb_ctx: ?*anyopaque = null,

        fn init(self: *Self, X: [*]const T, n: usize, dim: usize, c0: [*]const T, k: usize, nth: usize, assign: [*]i32, bounded: bool) !void {
            const kp = (k + W - 1) / W * W;
            self.* = .{
                .X = X,
                .n = n,
                .dim = dim,
                .k = k,
                .kp = kp,
                .nth = nth,
                .assign = assign,
                .centers = try alloc.alloc(T, k * dim),
                .newc = try alloc.alloc(T, k * dim),
                .ct = try allocLines(T, dim * kp),
                .ctd = try allocLines(T, dim * kp),
                .cc = try allocLines(T, kp),
                .mu = try alloc.alloc(T, dim),
                .accs = try alloc.alloc(Acc, nth),
                .roundoff = @as(T, @floatFromInt(dim + 8)) * eps,
            };
            @memcpy(self.centers, c0[0 .. k * dim]);
            for (self.accs) |*a| {
                a.* = .{
                    .sums = try allocLines(T, k * dim),
                    .counts = try allocLines(u64, k),
                    .list = try allocLines(u32, tile),
                    .second = try allocLines(T, tile),
                    .row = try allocLines(T, kp),
                    .xc = try allocLines(T, 4 * dim),
                };
            }
            if (bounded) {
                self.upper = try allocLines(T, n);
                self.lower = try allocLines(T, n);
                self.half = try allocLines(T, k);
                self.movement = try allocLines(T, k);
            }
            // the dot form works relative to the mean of the start centers, which keeps the norms and its rounding small
            for (0..dim) |d| {
                var m: f64 = 0;
                for (0..k) |j| m += c0[j * dim + d];
                self.mu[d] = @floatCast(m / @as(f64, @floatFromInt(k)));
            }
            self.tables(self.centers, 0, k);
            self.finishTables();
        }

        fn deinit(self: *Self) void {
            for (self.accs) |a| {
                alloc.free(a.sums);
                alloc.free(a.counts);
                alloc.free(a.list);
                alloc.free(a.second);
                alloc.free(a.row);
                alloc.free(a.xc);
            }
            alloc.free(self.accs);
            alloc.free(self.centers);
            alloc.free(self.newc);
            alloc.free(self.ct);
            alloc.free(self.ctd);
            alloc.free(self.cc);
            alloc.free(self.mu);
            if (self.upper.len > 0) {
                alloc.free(self.upper);
                alloc.free(self.lower);
                alloc.free(self.half);
                alloc.free(self.movement);
            }
        }

        // transposed coordinates (inf padded), -2 * centered coordinates (0 padded), centered squared norms (inf padded)
        fn tables(self: *Self, c: []const T, j0: usize, j1: usize) void {
            const kp = self.kp;
            for (j0..j1) |j| {
                var nn: T = 0;
                for (0..self.dim) |d| {
                    const v = c[j * self.dim + d];
                    const vc = v - self.mu[d];
                    self.ct[d * kp + j] = v;
                    self.ctd[d * kp + j] = -2 * vc;
                    nn += vc * vc;
                }
                self.cc[j] = nn;
            }
        }

        fn finishTables(self: *Self) void {
            const kp = self.kp;
            for (self.k..kp) |j| {
                for (0..self.dim) |d| {
                    self.ct[d * kp + j] = inf;
                    self.ctd[d * kp + j] = 0;
                }
                self.cc[j] = inf;
            }
            var m: T = 0;
            for (self.cc[0..self.k]) |v| m = @max(m, v);
            self.ccmax = m;
        }

        // ------------------------------------------------------------------ kernels

        // closest of the centers, first on ties, and the second smallest value, for F frames
        inline fn block(self: *const Self, comptime form: Form, comptime F: usize, comptime R: usize, comptime DIM: usize, fr: [F][*]const T, idx: *[F]usize, mn: *[F]T, sec: *[F]T) void {
            var m1: [F]V = @splat(@as(V, @splat(inf)));
            var m2: [F]V = m1;
            var ix: [F]V = @splat(@as(V, @splat(-1)));
            var g: usize = 0;
            while (g + R * W <= self.kp) : (g += R * W) self.group(form, F, R, DIM, fr, g, &m1, &m2, &ix);
            while (g < self.kp) : (g += W) self.group(form, F, 1, DIM, fr, g, &m1, &m2, &ix);
            inline for (0..F) |f| {
                const lo = @reduce(.Min, m1[f]);
                const win = @reduce(.Min, @select(T, m1[f] == @as(V, @splat(lo)), ix[f], @as(V, @splat(inf))));
                const s1 = @reduce(.Min, m2[f]);
                const s2 = @reduce(.Min, @select(T, ix[f] == @as(V, @splat(win)), @as(V, @splat(inf)), m1[f]));
                idx[f] = if (win >= 0 and win < inf) @intFromFloat(win) else 0;
                mn[f] = lo;
                sec[f] = @min(s1, s2);
            }
        }

        inline fn group(self: *const Self, comptime form: Form, comptime F: usize, comptime R: usize, comptime DIM: usize, fr: [F][*]const T, g: usize, m1: *[F]V, m2: *[F]V, ix: *[F]V) void {
            const kp = self.kp;
            const tbl = if (form == .dot) self.ctd.ptr else self.ct.ptr;
            var acc: [F][R]V = undefined;
            inline for (0..F) |f| inline for (0..R) |r| {
                acc[f][r] = if (form == .dot) self.cc.ptr[g + r * W ..][0..W].* else @splat(0);
            };
            const dim = if (DIM != 0) DIM else self.dim;
            if (DIM != 0) {
                inline for (0..DIM) |d| dimStep(form, F, R, tbl + d * kp + g, fr, d, &acc);
            } else {
                for (0..dim) |d| dimStep(form, F, R, tbl + d * kp + g, fr, d, &acc);
            }
            inline for (0..R) |r| {
                const ids = lane_ids + @as(V, @splat(@as(T, @floatFromInt(g + r * W))));
                inline for (0..F) |f| {
                    const v = acc[f][r];
                    const lt = v < m1[f];
                    const mx = @select(T, lt, m1[f], v);
                    m2[f] = @select(T, mx < m2[f], mx, m2[f]);
                    m1[f] = @select(T, lt, v, m1[f]);
                    ix[f] = @select(T, lt, ids, ix[f]);
                }
            }
        }

        inline fn dimStep(comptime form: Form, comptime F: usize, comptime R: usize, base: [*]const T, fr: [F][*]const T, d: usize, acc: *[F][R]V) void {
            var c: [R]V = undefined;
            inline for (0..R) |r| c[r] = base[r * W ..][0..W].*;
            inline for (0..F) |f| {
                const xb: V = @splat(fr[f][d]);
                inline for (0..R) |r| {
                    if (form == .dot) {
                        acc[f][r] = if (has_fma) @mulAdd(V, xb, c[r], acc[f][r]) else acc[f][r] + xb * c[r];
                    } else {
                        const df = xb - c[r];
                        acc[f][r] = if (has_fma) @mulAdd(V, df, df, acc[f][r]) else acc[f][r] + df * df;
                    }
                }
            }
        }

        // searches the frames of list; writes their assignment and the squared lower bound to second
        fn searchList(self: *const Self, comptime v: Variant, comptime DIM: usize, list: []const u32, second: []T, xc: []T) void {
            const bl = comptime blocking(v);
            const F = bl.F;
            const dim = self.dim;
            var p: usize = 0;
            while (p < list.len) : (p += F) {
                var fr: [F][*]const T = undefined;
                inline for (0..F) |f| fr[f] = self.X + @as(usize, list[@min(p + f, list.len - 1)]) * dim;
                var frc = fr;
                if (bl.form == .dot) {
                    inline for (0..F) |f| {
                        for (0..dim) |d| xc[f * dim + d] = fr[f][d] - self.mu[d];
                        frc[f] = xc.ptr + f * dim;
                    }
                }
                var idx: [F]usize = undefined;
                var mn: [F]T = undefined;
                var sec: [F]T = undefined;
                self.block(bl.form, F, bl.R, DIM, frc, &idx, &mn, &sec);
                inline for (0..F) |f| {
                    if (p + f < list.len) {
                        var j = idx[f];
                        var s = sec[f];
                        if (bl.form == .dot) {
                            var xx: T = 0;
                            for (0..dim) |d| xx += frc[f][d] * frc[f][d];
                            const e = @as(T, @floatFromInt(dim + 8)) * eps * (2 * xx + 4 * self.ccmax);
                            if (!(s - mn[f] > 4 * e)) {
                                // too close to call in the dot form, exact search
                                _ = fallbacks.fetchAdd(1, .monotonic);
                                var one_i: [1]usize = undefined;
                                var one_m: [1]T = undefined;
                                var one_s: [1]T = undefined;
                                self.block(.sqdiff, 1, 4, DIM, .{fr[f]}, &one_i, &one_m, &one_s);
                                j = one_i[0];
                                s = one_s[0];
                            } else {
                                s = @max(s + xx - e, 0);
                            }
                        }
                        self.assign[list[p + f]] = @intCast(j);
                        second[p + f] = s;
                    }
                }
            }
        }

        fn search(self: *const Self, v: Variant, list: []const u32, second: []T, xc: []T) void {
            switch (v) {
                inline else => |vv| switch (self.dim) {
                    2 => self.searchList(vv, 2, list, second, xc),
                    3 => self.searchList(vv, 3, list, second, xc),
                    else => self.searchList(vv, 0, list, second, xc),
                },
            }
        }

        // ------------------------------------------------------------------ passes

        const Pass = struct { e: *Self, v: Variant };

        fn addFrame(self: *const Self, a: *Acc, i: usize, c: usize) void {
            a.counts[c] += 1;
            const x = self.X + i * self.dim;
            const s = a.sums.ptr + c * self.dim;
            for (0..self.dim) |d| s[d] += x[d];
        }

        // full search of every frame, no bounds
        fn jobStep(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const a = &self.accs[tid];
            @memset(a.sums, 0);
            @memset(a.counts, 0);
            var cost: f64 = 0;
            const r = threadRange(self.n, tid, nth);
            var t0 = r[0];
            while (t0 < r[1]) : (t0 += tile) {
                const t1 = @min(t0 + tile, r[1]);
                for (t0..t1, 0..) |i, q| a.list[q] = @intCast(i);
                self.search(p.v, a.list[0 .. t1 - t0], a.second, a.xc);
                for (t0..t1) |i| {
                    const c: usize = @intCast(self.assign[i]);
                    cost += exactSq(T, self.X + i * self.dim, self.centers.ptr + c * self.dim, self.dim);
                    self.addFrame(a, i, c);
                }
            }
            a.cost64 = cost;
        }

        // assignment pass of the bounded loop, with the bound update of the previous center update folded in
        fn jobAssign(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const a = &self.accs[tid];
            @memset(a.sums, 0);
            @memset(a.counts, 0);
            const dim = self.dim;
            const inflated = 1 + 4 * self.roundoff;
            const deflated = 1 - self.roundoff;
            const deflated2 = 1 - 2 * eps;
            const upper = self.upper;
            const lower = self.lower;
            var cost: T = 0;
            var nsearched: u64 = 0;
            const r = threadRange(self.n, tid, nth);
            var t0 = r[0];
            while (t0 < r[1]) : (t0 += tile) {
                const t1 = @min(t0 + tile, r[1]);
                var m: usize = 0;
                for (t0..t1) |i| {
                    const c: usize = @intCast(self.assign[i]);
                    const x = self.X + i * dim;
                    if (self.do_update) {
                        upper[i] = exactDist(T, x, self.centers.ptr + c * dim, dim);
                        const mv = if (c == self.farthest) self.mv_second else self.mv_far;
                        lower[i] = @max(lower[i] - mv, 0) * deflated2;
                    }
                    if (!(self.valid and upper[i] * inflated < @max(self.half[c], lower[i]))) {
                        a.list[m] = @intCast(i);
                        m += 1;
                    }
                }
                self.search(p.v, a.list[0..m], a.second, a.xc);
                for (a.list[0..m], a.second[0..m]) |i, s| {
                    const c: usize = @intCast(self.assign[i]);
                    lower[i] = @sqrt(s) * deflated;
                    upper[i] = exactDist(T, self.X + i * dim, self.centers.ptr + c * dim, dim);
                }
                nsearched += m;
                for (t0..t1) |i| {
                    cost += upper[i] * upper[i];
                    self.addFrame(a, i, @intCast(self.assign[i]));
                }
            }
            a.cost = cost;
            a.nsearched = nsearched;
        }

        // means of the assigned frames, summed in thread order; centers without frames stay
        fn jobMerge(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const dim = self.dim;
            const r = threadRange(self.k, tid, nth);
            for (r[0]..r[1]) |j| {
                var cnt: u64 = 0;
                for (self.accs) |*a| cnt += a.counts[j];
                for (0..dim) |d| {
                    if (cnt == 0) {
                        self.newc[j * dim + d] = self.centers[j * dim + d];
                    } else {
                        var s: T = 0;
                        for (self.accs) |*a| s += a.sums[j * dim + d];
                        self.newc[j * dim + d] = s / @as(T, @floatFromInt(cnt));
                    }
                }
                if (self.with_movement) {
                    self.movement[j] = exactDist(T, self.newc.ptr + j * dim, self.centers.ptr + j * dim, dim);
                }
            }
            if (self.with_movement) self.tables(self.newc, r[0], r[1]);
        }

        // half the distance of each center to its closest other center
        fn jobHalf(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const r = threadRange(self.k, tid, nth);
            for (r[0]..r[1]) |j| {
                var one_i: [1]usize = undefined;
                var one_m: [1]T = undefined;
                var one_s: [1]T = undefined;
                const fr: [1][*]const T = .{self.centers.ptr + j * self.dim};
                switch (self.dim) {
                    2 => self.block(.sqdiff, 1, 4, 2, fr, &one_i, &one_m, &one_s),
                    3 => self.block(.sqdiff, 1, 4, 3, fr, &one_i, &one_m, &one_s),
                    else => self.block(.sqdiff, 1, 4, 0, fr, &one_i, &one_m, &one_s),
                }
                self.half[j] = @sqrt(one_s[0]) / 2 * (1 - self.roundoff);
            }
        }

        // ------------------------------------------------------------------ custom metric as C function pointers
        const PairFn = *const fn (?*anyopaque, [*]const T, [*]const T, usize) callconv(.c) T;
        const BatchFn = *const fn (?*anyopaque, [*]const T, [*]const T, usize, usize, [*]T) callconv(.c) void;

        fn jobStepCallback(p: *const Pass, tid: usize, nth: usize) void {
            const self = p.e;
            const a = &self.accs[tid];
            @memset(a.sums, 0);
            @memset(a.counts, 0);
            const dim = self.dim;
            const k = self.k;
            const row = a.row.ptr;
            var cost: f64 = 0;
            const r = threadRange(self.n, tid, nth);
            for (r[0]..r[1]) |i| {
                const x = self.X + i * dim;
                if (self.cb_kind == 0) {
                    const f: PairFn = @ptrCast(@alignCast(self.cb_fn.?));
                    for (0..k) |j| row[j] = f(self.cb_ctx, x, self.centers.ptr + j * dim, dim);
                } else {
                    const f: BatchFn = @ptrCast(@alignCast(self.cb_fn.?));
                    f(self.cb_ctx, x, self.centers.ptr, k, dim, row);
                }
                var best: usize = 0;
                var lo = row[0];
                for (1..k) |j| {
                    if (row[j] < lo) {
                        lo = row[j];
                        best = j;
                    }
                }
                self.assign[i] = @intCast(best);
                cost += @as(f64, lo) * @as(f64, lo);
                self.addFrame(a, i, best);
            }
            a.cost64 = cost;
        }

        // ------------------------------------------------------------------ drivers

        fn step(pool: *Pool, X: [*]const T, n: usize, dim: usize, c0: [*]const T, k: usize, out_c: [*]T, out_a: [*]i32, out_cost: *f64, v: Variant, cb_kind: c_int, cb_fn: ?*const anyopaque, cb_ctx: ?*anyopaque) c_int {
            var e: Self = undefined;
            e.init(X, n, dim, c0, k, pool.n, out_a, false) catch return -1;
            defer e.deinit();
            e.cb_kind = cb_kind;
            e.cb_fn = cb_fn;
            e.cb_ctx = cb_ctx;
            const pass: Pass = .{ .e = &e, .v = v };
            if (cb_fn != null) run(pool, &pass, jobStepCallback) else run(pool, &pass, jobStep);
            run(pool, &pass, jobMerge);
            var cost: f64 = 0;
            for (e.accs) |*a| cost += a.cost64;
            out_cost.* = cost;
            @memcpy(out_c[0 .. k * dim], e.newc);
            return 0;
        }

        fn loop(pool: *Pool, X: [*]const T, n: usize, dim: usize, c0: [*]const T, k: usize, iters: usize, out_c: [*]T, out_a: [*]i32, inertias: [*]f64, nsearched: [*]u64, v: Variant) c_int {
            var e: Self = undefined;
            e.init(X, n, dim, c0, k, pool.n, out_a, true) catch return -1;
            defer e.deinit();
            e.with_movement = true;
            // the first pass reads the assignment before it writes it
            @memset(out_a[0..n], 0);
            const pass: Pass = .{ .e = &e, .v = v };
            run(pool, &pass, jobAssign);
            nsearched[0] = e.searchedCount();
            for (0..iters) |it| {
                run(pool, &pass, jobMerge);
                e.finishTables();
                e.boundsAfterUpdate();
                std.mem.swap([]T, &e.centers, &e.newc);
                run(pool, &pass, jobHalf);
                run(pool, &pass, jobAssign);
                var cost: T = 0;
                for (e.accs) |*a| cost += a.cost;
                inertias[it] = cost;
                nsearched[it + 1] = e.searchedCount();
            }
            @memcpy(out_c[0 .. k * dim], e.centers);
            return 0;
        }

        fn searchedCount(self: *const Self) u64 {
            var s: u64 = 0;
            for (self.accs) |*a| s += a.nsearched;
            return s;
        }

        // largest and second largest movement, as in BoundedLloyd::updateBounds
        fn boundsAfterUpdate(self: *Self) void {
            var far: usize = 0;
            var fm: T = 0;
            var sm: T = 0;
            self.valid = true;
            for (self.movement[0..self.k], 0..) |m0, j| {
                if (!std.math.isFinite(m0)) self.valid = false;
                const m = m0 * (1 + self.roundoff);
                if (m > fm) {
                    sm = fm;
                    fm = m;
                    far = j;
                } else if (m > sm) {
                    sm = m;
                }
            }
            self.farthest = far;
            self.mv_far = fm;
            self.mv_second = sm;
            self.do_update = true;
        }
    };
}

fn poolOf(p: ?*anyopaque) *Pool {
    return @ptrCast(@alignCast(p.?));
}

export fn km_step_f32(p: ?*anyopaque, X: [*]const f32, n: usize, dim: usize, c: [*]const f32, k: usize, out_c: [*]f32, out_a: [*]i32, out_cost: *f64, v: c_int) c_int {
    return Engine(f32).step(poolOf(p), X, n, dim, c, k, out_c, out_a, out_cost, @enumFromInt(v), 0, null, null);
}

export fn km_step_f64(p: ?*anyopaque, X: [*]const f64, n: usize, dim: usize, c: [*]const f64, k: usize, out_c: [*]f64, out_a: [*]i32, out_cost: *f64, v: c_int) c_int {
    return Engine(f64).step(poolOf(p), X, n, dim, c, k, out_c, out_a, out_cost, @enumFromInt(v), 0, null, null);
}

export fn km_step_cb_f32(p: ?*anyopaque, X: [*]const f32, n: usize, dim: usize, c: [*]const f32, k: usize, out_c: [*]f32, out_a: [*]i32, out_cost: *f64, kind: c_int, f: ?*const anyopaque, ctx: ?*anyopaque) c_int {
    return Engine(f32).step(poolOf(p), X, n, dim, c, k, out_c, out_a, out_cost, .a, kind, f, ctx);
}

export fn km_step_cb_f64(p: ?*anyopaque, X: [*]const f64, n: usize, dim: usize, c: [*]const f64, k: usize, out_c: [*]f64, out_a: [*]i32, out_cost: *f64, kind: c_int, f: ?*const anyopaque, ctx: ?*anyopaque) c_int {
    return Engine(f64).step(poolOf(p), X, n, dim, c, k, out_c, out_a, out_cost, .a, kind, f, ctx);
}

export fn km_loop_f32(p: ?*anyopaque, X: [*]const f32, n: usize, dim: usize, c: [*]const f32, k: usize, iters: c_int, out_c: [*]f32, out_a: [*]i32, inertias: [*]f64, nsearched: [*]u64, v: c_int) c_int {
    return Engine(f32).loop(poolOf(p), X, n, dim, c, k, @intCast(iters), out_c, out_a, inertias, nsearched, @enumFromInt(v));
}

export fn km_loop_f64(p: ?*anyopaque, X: [*]const f64, n: usize, dim: usize, c: [*]const f64, k: usize, iters: c_int, out_c: [*]f64, out_a: [*]i32, inertias: [*]f64, nsearched: [*]u64, v: c_int) c_int {
    return Engine(f64).loop(poolOf(p), X, n, dim, c, k, @intCast(iters), out_c, out_a, inertias, nsearched, @enumFromInt(v));
}

var fallbacks: std.atomic.Value(u64) = .init(0);

// frames the dot-form kernel handed to the exact search since the last call
export fn km_fallbacks() u64 {
    return fallbacks.swap(0, .monotonic);
}

export fn km_info() [*:0]const u8 {
    return std.fmt.comptimePrint("vec_bits={d} fma={} regs={d} lanes_f32={d} lanes_f64={d}", .{ vec_bits, has_fma, n_vregs, lanes(f32), lanes(f64) });
}
