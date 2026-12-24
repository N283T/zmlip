//! Multi-threaded SIMD CPU compute backend with optional macOS Accelerate
//! `cblas_sgemm` (AMX) acceleration via runtime `dlopen`.
//!
//! All operations are strictly FP32 IEEE-consistent and deterministic.

const std = @import("std");
const builtin = @import("builtin");

const Vec8 = @Vector(8, f32);
const Vec4 = @Vector(4, f32);

const CblasSgemmFn = *const fn (
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) callconv(.c) void;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

var accel_sgemm: ?CblasSgemmFn = null;
var accel_once: std.atomic.Value(u8) = .init(0);

fn getAccelerateSgemm() ?CblasSgemmFn {
    if (comptime builtin.os.tag != .macos) return null;
    switch (accel_once.load(.acquire)) {
        1 => return null,
        2 => return accel_sgemm,
        else => {},
    }
    const handle = std.c.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", .{ .LAZY = true });
    const sym = if (handle) |h| std.c.dlsym(h, "cblas_sgemm") else null;
    if (sym) |s| {
        accel_sgemm = @ptrCast(@alignCast(s));
        accel_once.store(2, .release);
        return accel_sgemm;
    }
    accel_once.store(1, .release);
    return null;
}

pub const Pool = struct {
    const max_workers = 31;

    n_threads: usize,
    n_workers: usize = 0,
    workers: [max_workers]std.Thread = undefined,
    threaded_io: std.Io.Threaded = .init_single_threaded,

    job_fn: ?*const fn (ctx: *const anyopaque, start: usize, end: usize) void = null,
    job_ctx: *const anyopaque = undefined,
    job_total: usize = 0,
    job_chunk: usize = 1,
    next_item: std.atomic.Value(usize) = .init(0),
    epoch: std.atomic.Value(u32) = .init(0),
    done_count: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),
    use_accelerate: bool = false,

    pub fn create(n_threads_req: usize) !*Pool {
        const hw = std.Thread.getCpuCount() catch 1;
        const req = if (n_threads_req == 0) @min(hw, @as(usize, 16)) else n_threads_req;
        const n_threads = @max(@as(usize, 1), @min(req, @as(usize, max_workers + 1)));

        const self = try std.heap.smp_allocator.create(Pool);
        errdefer std.heap.smp_allocator.destroy(self);
        self.* = .{
            .n_threads = n_threads,
            .use_accelerate = (builtin.os.tag == .macos and getAccelerateSgemm() != null),
        };
        var spawned: usize = 0;
        errdefer {
            self.n_workers = spawned;
            self.stopWorkers();
        }
        while (spawned < n_threads - 1) : (spawned += 1) {
            self.workers[spawned] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
        }
        self.n_workers = spawned;
        self.n_threads = spawned + 1;
        return self;
    }

    fn stopWorkers(self: *Pool) void {
        if (self.n_workers == 0) return;
        self.shutdown.store(1, .release);
        _ = self.epoch.fetchAdd(1, .release);
        self.threaded_io.io().futexWake(u32, &self.epoch.raw, @intCast(self.n_workers));
        for (self.workers[0..self.n_workers]) |th| th.join();
        self.n_workers = 0;
    }

    pub fn destroy(self: *Pool) void {
        self.stopWorkers();
        std.heap.smp_allocator.destroy(self);
    }

    fn workerMain(self: *Pool) void {
        var my_epoch: u32 = 0;
        const io = self.threaded_io.io();
        while (true) {
            var cur = self.epoch.load(.acquire);
            if (cur == my_epoch) {
                var spin: u32 = 0;
                while (spin < 2000) : (spin += 1) {
                    std.atomic.spinLoopHint();
                    cur = self.epoch.load(.acquire);
                    if (cur != my_epoch) break;
                }
                while (cur == my_epoch) {
                    io.futexWaitUncancelable(u32, &self.epoch.raw, my_epoch);
                    cur = self.epoch.load(.acquire);
                }
            }
            if (self.shutdown.load(.acquire) != 0) return;
            my_epoch = cur;

            const f = self.job_fn.?;
            const ctx = self.job_ctx;
            const total = self.job_total;
            const chunk = self.job_chunk;
            while (true) {
                const s = self.next_item.fetchAdd(chunk, .monotonic);
                if (s >= total) break;
                const e = @min(s + chunk, total);
                f(ctx, s, e);
            }

            const prev = self.done_count.fetchAdd(1, .release);
            if (prev + 1 == self.n_workers) {
                io.futexWake(u32, &self.done_count.raw, 1);
            }
        }
    }

    pub fn parallelFor(
        self: *Pool,
        total: usize,
        grain: usize,
        ctx_ptr: anytype,
        comptime func: fn (@TypeOf(ctx_ptr), usize, usize) void,
    ) void {
        if (total == 0) return;
        const g = @max(@as(usize, 1), grain);
        if (self.n_workers == 0 or total <= g) {
            func(ctx_ptr, 0, total);
            return;
        }
        const CtxPtr = @TypeOf(ctx_ptr);
        const Wrapper = struct {
            fn call(raw: *const anyopaque, s: usize, e: usize) void {
                const typed: CtxPtr = @ptrCast(@alignCast(raw));
                func(typed, s, e);
            }
        };
        const target_chunks = self.n_threads * 4;
        const chunk = @max(g, (total + target_chunks - 1) / target_chunks);
        self.job_fn = &Wrapper.call;
        self.job_ctx = @ptrCast(ctx_ptr);
        self.job_total = total;
        self.job_chunk = chunk;
        self.next_item.store(0, .monotonic);
        self.done_count.store(0, .monotonic);

        const io = self.threaded_io.io();
        _ = self.epoch.fetchAdd(1, .release);
        io.futexWake(u32, &self.epoch.raw, @intCast(self.n_workers));

        while (true) {
            const s = self.next_item.fetchAdd(chunk, .monotonic);
            if (s >= total) break;
            const e = @min(s + chunk, total);
            func(ctx_ptr, s, e);
        }

        const expected: u32 = @intCast(self.n_workers);
        var done = self.done_count.load(.acquire);
        if (done < expected) {
            var spin: u32 = 0;
            while (spin < 2000) : (spin += 1) {
                std.atomic.spinLoopHint();
                done = self.done_count.load(.acquire);
                if (done >= expected) break;
            }
            while (done < expected) {
                io.futexWaitUncancelable(u32, &self.done_count.raw, done);
                done = self.done_count.load(.acquire);
            }
        }
    }
};

inline fn dotSimd(a: [*]const f32, b: [*]const f32, k: usize) f32 {
    var acc0: Vec8 = @splat(0.0);
    var acc1: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= k) : (i += 16) {
        const a0: Vec8 = a[i..][0..8].*;
        const b0: Vec8 = b[i..][0..8].*;
        const a1: Vec8 = a[i + 8 ..][0..8].*;
        const b1: Vec8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec8, a0, b0, acc0);
        acc1 = @mulAdd(Vec8, a1, b1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i + 4 <= k) : (i += 4) {
        const a4: Vec4 = a[i..][0..4].*;
        const b4: Vec4 = b[i..][0..4].*;
        sum += @reduce(.Add, a4 * b4);
    }
    while (i < k) : (i += 1) sum = @mulAdd(f32, a[i], b[i], sum);
    return sum;
}

/// Computes `Y[M, N] = X[M, K] @ W[N, K]^T` (`trans_w = true`, linear forward)
/// or `Y[M, N] = X[M, K] @ W[K, N]` (`trans_w = false`, linear backward `dX = dY @ W`).
/// If `bias` is non-null, adds `bias[n]`. If `apply_silu` is true, applies `SiLU` in place.
/// If `beta != 0`, accumulates `Y = beta * Y + X @ W^?`.
pub fn linear(
    pool: *Pool,
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    y: []f32,
    m: usize,
    n: usize,
    k: usize,
    trans_w: bool,
    beta: f32,
    apply_silu: bool,
) void {
    if (m == 0 or n == 0 or k == 0) return;
    if (pool.use_accelerate and (m * n * k >= 65536)) {
        const sgemm = accel_sgemm.?;
        const tb: c_int = if (trans_w) CBLAS_TRANS else CBLAS_NO_TRANS;
        const ldb: c_int = @intCast(if (trans_w) k else n);
        sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            tb,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            1.0,
            x.ptr,
            @intCast(k),
            w.ptr,
            ldb,
            beta,
            y.ptr,
            @intCast(n),
        );
    } else if (trans_w) {
        const Ctx = struct { x: []const f32, w: []const f32, y: []f32, n: usize, k: usize, beta: f32 };
        const ctx: Ctx = .{ .x = x, .w = w, .y = y, .n = n, .k = k, .beta = beta };
        const grain = @max(@as(usize, 1), 32768 / @max(@as(usize, 1), n * k));
        pool.parallelFor(m, grain, &ctx, struct {
            fn work(c: *const Ctx, r0: usize, r1: usize) void {
                for (r0..r1) |i| {
                    const xr = c.x.ptr + i * c.k;
                    const yr = c.y.ptr + i * c.n;
                    for (0..c.n) |j| {
                        const acc = dotSimd(xr, c.w.ptr + j * c.k, c.k);
                        yr[j] = if (c.beta == 0.0) acc else c.beta * yr[j] + acc;
                    }
                }
            }
        }.work);
    } else {
        // Y[M, N] = beta * Y + X[M, K] @ W[K, N] (row-wise axpy for cache locality)
        const Ctx = struct { x: []const f32, w: []const f32, y: []f32, n: usize, k: usize, beta: f32 };
        const ctx: Ctx = .{ .x = x, .w = w, .y = y, .n = n, .k = k, .beta = beta };
        const grain = @max(@as(usize, 1), 32768 / @max(@as(usize, 1), n * k));
        pool.parallelFor(m, grain, &ctx, struct {
            fn work(c: *const Ctx, r0: usize, r1: usize) void {
                for (r0..r1) |i| {
                    const xr = c.x.ptr + i * c.k;
                    const yr = c.y.ptr + i * c.n;
                    if (c.beta == 0.0) {
                        @memset(yr[0..c.n], 0.0);
                    } else if (c.beta != 1.0) {
                        for (0..c.n) |j| yr[j] *= c.beta;
                    }
                    for (0..c.k) |kk| {
                        const xv = xr[kk];
                        if (xv == 0.0) continue;
                        const wr = c.w.ptr + kk * c.n;
                        const vx: Vec8 = @splat(xv);
                        var j: usize = 0;
                        while (j + 8 <= c.n) : (j += 8) {
                            const yv: Vec8 = yr[j..][0..8].*;
                            const wv: Vec8 = wr[j..][0..8].*;
                            yr[j..][0..8].* = @mulAdd(Vec8, vx, wv, yv);
                        }
                        while (j < c.n) : (j += 1) yr[j] = @mulAdd(f32, xv, wr[j], yr[j]);
                    }
                }
            }
        }.work);
    }

    if (bias != null or apply_silu) {
        const Ctx = struct { y: []f32, bias: ?[]const f32, n: usize, apply_silu: bool };
        const ctx: Ctx = .{ .y = y, .bias = bias, .n = n, .apply_silu = apply_silu };
        const grain = @max(@as(usize, 1), 16384 / @max(@as(usize, 1), n));
        pool.parallelFor(m, grain, &ctx, struct {
            fn work(c: *const Ctx, r0: usize, r1: usize) void {
                for (r0..r1) |i| {
                    const yr = c.y.ptr + i * c.n;
                    if (c.bias) |b| {
                        var j: usize = 0;
                        while (j + 8 <= c.n) : (j += 8) {
                            const yv: Vec8 = yr[j..][0..8].*;
                            const bv: Vec8 = b.ptr[j..][0..8].*;
                            yr[j..][0..8].* = yv + bv;
                        }
                        while (j < c.n) : (j += 1) yr[j] += b[j];
                    }
                    if (c.apply_silu) {
                        for (0..c.n) |j| {
                            const v = yr[j];
                            yr[j] = v / (1.0 + @exp(-v));
                        }
                    }
                }
            }
        }.work);
    }
}

/// Forward RMSNorm: `y[i, j] = x[i, j] * rsqrt(mean(x[i]^2) + eps) * w[j]`.
/// Optionally saves `inv_rms[i]` for analytical VJP backward pass.
pub fn rmsNormFwd(
    pool: *Pool,
    x: []const f32,
    w: []const f32,
    y: []f32,
    inv_rms_out: ?[]f32,
    rows: usize,
    dim: usize,
    eps: f32,
) void {
    const Ctx = struct { x: []const f32, w: []const f32, y: []f32, inv_rms: ?[]f32, dim: usize, eps: f32 };
    const ctx: Ctx = .{ .x = x, .w = w, .y = y, .inv_rms = inv_rms_out, .dim = dim, .eps = eps };
    const grain = @max(@as(usize, 1), 16384 / @max(@as(usize, 1), dim));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn work(c: *const Ctx, r0: usize, r1: usize) void {
            const inv_d = 1.0 / @as(f32, @floatFromInt(c.dim));
            for (r0..r1) |i| {
                const xr = c.x.ptr + i * c.dim;
                const yr = c.y.ptr + i * c.dim;
                var acc: Vec8 = @splat(0.0);
                var j: usize = 0;
                while (j + 8 <= c.dim) : (j += 8) {
                    const v: Vec8 = xr[j..][0..8].*;
                    acc = @mulAdd(Vec8, v, v, acc);
                }
                var sum2 = @reduce(.Add, acc);
                while (j < c.dim) : (j += 1) sum2 = @mulAdd(f32, xr[j], xr[j], sum2);
                const rstd = 1.0 / @sqrt(sum2 * inv_d + c.eps);
                if (c.inv_rms) |ir| ir[i] = rstd;
                const vr: Vec8 = @splat(rstd);
                j = 0;
                while (j + 8 <= c.dim) : (j += 8) {
                    const xv: Vec8 = xr[j..][0..8].*;
                    const wv: Vec8 = c.w.ptr[j..][0..8].*;
                    yr[j..][0..8].* = xv * vr * wv;
                }
                while (j < c.dim) : (j += 1) yr[j] = xr[j] * rstd * c.w[j];
            }
        }
    }.work);
}

/// Backward RMSNorm: given `x`, `w`, `inv_rms`, and `dy`, writes `dx`.
/// `dx_j = r * (g_j - x_j * r^2 * (1/D) * sum_k g_k * x_k)` where `g_j = dy_j * w_j`.
pub fn rmsNormBwd(
    pool: *Pool,
    x: []const f32,
    w: []const f32,
    inv_rms: []const f32,
    dy: []const f32,
    dx: []f32,
    rows: usize,
    dim: usize,
) void {
    const Ctx = struct { x: []const f32, w: []const f32, ir: []const f32, dy: []const f32, dx: []f32, dim: usize };
    const ctx: Ctx = .{ .x = x, .w = w, .ir = inv_rms, .dy = dy, .dx = dx, .dim = dim };
    const grain = @max(@as(usize, 1), 16384 / @max(@as(usize, 1), dim));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn work(c: *const Ctx, r0: usize, r1: usize) void {
            const inv_d = 1.0 / @as(f32, @floatFromInt(c.dim));
            for (r0..r1) |i| {
                const xr = c.x.ptr + i * c.dim;
                const dyr = c.dy.ptr + i * c.dim;
                const dxr = c.dx.ptr + i * c.dim;
                const r = c.ir[i];
                var acc: Vec8 = @splat(0.0);
                var j: usize = 0;
                while (j + 8 <= c.dim) : (j += 8) {
                    const gv = @as(Vec8, dyr[j..][0..8].*) * @as(Vec8, c.w.ptr[j..][0..8].*);
                    const xv: Vec8 = xr[j..][0..8].*;
                    acc = @mulAdd(Vec8, gv, xv, acc);
                }
                var dot_gx = @reduce(.Add, acc);
                while (j < c.dim) : (j += 1) dot_gx = @mulAdd(f32, dyr[j] * c.w[j], xr[j], dot_gx);
                const coeff = dot_gx * inv_d * r * r;
                const vr: Vec8 = @splat(r);
                const vc: Vec8 = @splat(coeff);
                j = 0;
                while (j + 8 <= c.dim) : (j += 8) {
                    const gv = @as(Vec8, dyr[j..][0..8].*) * @as(Vec8, c.w.ptr[j..][0..8].*);
                    const xv: Vec8 = xr[j..][0..8].*;
                    dxr[j..][0..8].* = vr * @mulAdd(Vec8, -vc, xv, gv);
                }
                while (j < c.dim) : (j += 1) {
                    const g = dyr[j] * c.w[j];
                    dxr[j] = r * (g - coeff * xr[j]);
                }
            }
        }
    }.work);
}

/// Elementwise SiLU backward: `dx[i] = dy[i] * sig(x[i]) * (1 + x[i] * (1 - sig(x[i])))`.
pub fn siluBwd(pool: *Pool, pre_act: []const f32, dy: []const f32, dx: []f32) void {
    const n = pre_act.len;
    const Ctx = struct { x: []const f32, dy: []const f32, dx: []f32 };
    const ctx: Ctx = .{ .x = pre_act, .dy = dy, .dx = dx };
    pool.parallelFor(n, 8192, &ctx, struct {
        fn work(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |i| {
                const x = c.x[i];
                const sig = 1.0 / (1.0 + @exp(-x));
                c.dx[i] = c.dy[i] * sig * (1.0 + x * (1.0 - sig));
            }
        }
    }.work);
}
