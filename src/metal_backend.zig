//! Self-contained Apple Metal GPU backend for `zmlip` via Objective-C runtime
//! (`dlopen` + `objc_msgSend`). Requires no Xcode SDK or extra link flags.
//!
//! Uses `fastMathEnabled = false`, IEEE FP32 tiled GEMM kernels, persistent
//! GPU-resident model weights, reusable scratch buffer pools, and deterministic
//! CSR gather kernels so entire GNN forward/backward passes execute inside a
//! single `MTLCommandBuffer` submission with zero per-layer CPU round-trips.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

inline fn rt() *const Runtime {
    return &runtime.?;
}

inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsString(text: [*:0]const u8) ?Id {
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn nsText(s: ?Id) []const u8 {
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: Id,
    ptr: [*]u8,
    len: usize,

    pub fn deinit(self: Buffer) void {
        if (comptime enabled) release(self.obj);
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }
};

/// Persistent grow-only GPU buffer slot: reuses the underlying `MTLBuffer`
/// across layers and evaluations without allocation churn.
pub const ScratchBuf = struct {
    buf: ?Buffer = null,

    pub fn ensure(self: *ScratchBuf, g: *const Engine, byte_len: usize) !Buffer {
        const need = @max(byte_len, 16);
        if (self.buf) |b| {
            if (b.len >= need) return b;
            b.deinit();
            self.buf = null;
        }
        // Round up to 4 KiB pages (with modest headroom) to avoid thrashing on small size changes.
        const cap = (need + 4095) & ~@as(usize, 4095);
        const nb = try g.allocBuffer(cap);
        self.buf = nb;
        return nb;
    }

    pub fn ensureF32(self: *ScratchBuf, g: *const Engine, count: usize) !Buffer {
        return self.ensure(g, count * @sizeOf(f32));
    }

    pub fn ensureU32(self: *ScratchBuf, g: *const Engine, count: usize) !Buffer {
        return self.ensure(g, count * @sizeOf(u32));
    }

    pub fn uploadF32(self: *ScratchBuf, g: *const Engine, src: []const f32) !Buffer {
        const b = try self.ensure(g, src.len * @sizeOf(f32));
        if (src.len > 0) @memcpy(b.ptr[0 .. src.len * @sizeOf(f32)], std.mem.sliceAsBytes(src));
        return b;
    }

    pub fn uploadU32(self: *ScratchBuf, g: *const Engine, src: []const u32) !Buffer {
        const b = try self.ensure(g, src.len * @sizeOf(u32));
        if (src.len > 0) @memcpy(b.ptr[0 .. src.len * @sizeOf(u32)], std.mem.sliceAsBytes(src));
        return b;
    }

    pub fn deinit(self: *ScratchBuf) void {
        if (self.buf) |b| b.deinit();
        self.buf = null;
    }
};

pub const Pipeline = struct {
    obj: Id,

    pub fn deinit(self: Pipeline) void {
        if (comptime enabled) release(self.obj);
    }
};

const GemmParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    apply_silu: u32,
    trans_w: u32,
};

const NormParams = extern struct {
    rows: u32,
    dim: u32,
    eps: f32,
    pad: u32 = 0,
};

const GraphDimParams = extern struct {
    n_nodes: u32,
    n_edges: u32,
    dim: u32,
    pad: u32 = 0,
};

const shader_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct GemmParams {
    \\    uint m;
    \\    uint n;
    \\    uint k;
    \\    uint has_bias;
    \\    uint apply_silu;
    \\    uint trans_w;
    \\};
    \\
    \\struct NormParams {
    \\    uint rows;
    \\    uint dim;
    \\    float eps;
    \\    uint pad;
    \\};
    \\
    \\struct GraphDimParams {
    \\    uint n_nodes;
    \\    uint n_edges;
    \\    uint dim;
    \\    uint pad;
    \\};
    \\
    \\// Tiled FP32 GEMM: Y[M, N] = X[M, K] @ W^T (+ bias) (SiLU)
    \\// Each 16x16 threadgroup computes a 32x32 output tile (2x2 per thread).
    \\kernel void gemm_tiled(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *W [[buffer(1)]],
    \\    device const float *B [[buffer(2)]],
    \\    device float *Y [[buffer(3)]],
    \\    constant GemmParams &p [[buffer(4)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid [[thread_position_in_threadgroup]]
    \\) {
    \\    constexpr uint TM = 32;
    \\    constexpr uint TN = 32;
    \\    constexpr uint TK = 16;
    \\    threadgroup float As[TM][TK + 1];
    \\    threadgroup float Bs[TN][TK + 1];
    \\
    \\    uint row0 = tg_pos.y * TM;
    \\    uint col0 = tg_pos.x * TN;
    \\    uint ty = tid.y;
    \\    uint tx = tid.x;
    \\
    \\    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    \\    uint r0 = row0 + ty * 2;
    \\    uint c0 = col0 + tx * 2;
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += TK) {
    \\        uint kr = k0 + tx;
    \\        As[ty * 2 + 0][tx] = (r0 + 0 < p.m && kr < p.k) ? X[(r0 + 0) * p.k + kr] : 0.0f;
    \\        As[ty * 2 + 1][tx] = (r0 + 1 < p.m && kr < p.k) ? X[(r0 + 1) * p.k + kr] : 0.0f;
    \\
    \\        uint kb = k0 + ty;
    \\        if (p.trans_w != 0) {
    \\            uint cn0 = c0 + 0;
    \\            uint cn1 = c0 + 1;
    \\            Bs[tx * 2 + 0][ty] = (cn0 < p.n && kb < p.k) ? W[cn0 * p.k + kb] : 0.0f;
    \\            Bs[tx * 2 + 1][ty] = (cn1 < p.n && kb < p.k) ? W[cn1 * p.k + kb] : 0.0f;
    \\        } else {
    \\            uint cn0 = c0 + 0;
    \\            uint cn1 = c0 + 1;
    \\            Bs[tx * 2 + 0][ty] = (cn0 < p.n && kb < p.k) ? W[kb * p.n + cn0] : 0.0f;
    \\            Bs[tx * 2 + 1][ty] = (cn1 < p.n && kb < p.k) ? W[kb * p.n + cn1] : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < TK; ++kk) {
    \\            float a0 = As[ty * 2 + 0][kk];
    \\            float a1 = As[ty * 2 + 1][kk];
    \\            float b0 = Bs[tx * 2 + 0][kk];
    \\            float b1 = Bs[tx * 2 + 1][kk];
    \\            acc00 = fma(a0, b0, acc00);
    \\            acc01 = fma(a0, b1, acc01);
    \\            acc10 = fma(a1, b0, acc10);
    \\            acc11 = fma(a1, b1, acc11);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    float bv0 = (p.has_bias != 0 && c0 + 0 < p.n) ? B[c0 + 0] : 0.0f;
    \\    float bv1 = (p.has_bias != 0 && c0 + 1 < p.n) ? B[c0 + 1] : 0.0f;
    \\    acc00 += bv0; acc01 += bv1; acc10 += bv0; acc11 += bv1;
    \\    if (p.apply_silu != 0) {
    \\        acc00 = acc00 / (1.0f + exp(-acc00));
    \\        acc01 = acc01 / (1.0f + exp(-acc01));
    \\        acc10 = acc10 / (1.0f + exp(-acc10));
    \\        acc11 = acc11 / (1.0f + exp(-acc11));
    \\    }
    \\    if (r0 + 0 < p.m) {
    \\        if (c0 + 0 < p.n) Y[(r0 + 0) * p.n + (c0 + 0)] = acc00;
    \\        if (c0 + 1 < p.n) Y[(r0 + 0) * p.n + (c0 + 1)] = acc01;
    \\    }
    \\    if (r0 + 1 < p.m) {
    \\        if (c0 + 0 < p.n) Y[(r0 + 1) * p.n + (c0 + 0)] = acc10;
    \\        if (c0 + 1 < p.n) Y[(r0 + 1) * p.n + (c0 + 1)] = acc11;
    \\    }
    \\}
    \\
    \\kernel void rms_norm_fwd(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *W [[buffer(1)]],
    \\    device float *Y [[buffer(2)]],
    \\    device float *inv_rms [[buffer(3)]],
    \\    constant NormParams &p [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg_size [[threads_per_threadgroup]]
    \\) {
    \\    if (row >= p.rows) return;
    \\    device const float *xr = X + row * p.dim;
    \\    device float *yr = Y + row * p.dim;
    \\    float sum2 = 0.0f;
    \\    for (uint j = tid; j < p.dim; j += tg_size) {
    \\        float v = xr[j];
    \\        sum2 = fma(v, v, sum2);
    \\    }
    \\    sum2 = simd_sum(sum2);
    \\    threadgroup float scratch[8];
    \\    if ((tid & 31) == 0) scratch[tid >> 5] = sum2;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float total = 0.0f;
    \\    uint nw = tg_size >> 5;
    \\    for (uint w = 0; w < nw; ++w) total += scratch[w];
    \\    float r = rsqrt(total / float(p.dim) + p.eps);
    \\    if (tid == 0) inv_rms[row] = r;
    \\    for (uint j = tid; j < p.dim; j += tg_size) {
    \\        yr[j] = xr[j] * r * W[j];
    \\    }
    \\}
    \\
    \\kernel void silu_fwd(
    \\    device const float *X [[buffer(0)]],
    \\    device float *Y [[buffer(1)]],
    \\    constant uint &count [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    Y[i] = x / (1.0f + exp(-x));
    \\}
    \\
    \\kernel void silu_bwd(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *dY [[buffer(1)]],
    \\    device float *dX [[buffer(2)]],
    \\    constant uint &count [[buffer(3)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    float sig = 1.0f / (1.0f + exp(-x));
    \\    dX[i] = dY[i] * sig * (1.0f + x * (1.0f - sig));
    \\}
    \\
    \\kernel void gelu_fwd(
    \\    device const float *X [[buffer(0)]],
    \\    device float *Y [[buffer(1)]],
    \\    constant uint &count [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    // Exact erf-based GELU matching torch.nn.GELU()
    \\    float t = x * 0.7071067811865475244f;
    \\    // Abramowitz-Stegun 7.1.26 erf approximation (< 1.5e-7 max error)
    \\    float s = (t < 0.0f) ? -1.0f : 1.0f;
    \\    float ax = abs(t);
    \\    float u = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float poly = u * (0.254829592f + u * (-0.284496736f + u * (1.421413741f + u * (-1.453152027f + u * 1.061405429f))));
    \\    float e = s * (1.0f - poly * exp(-ax * ax));
    \\    Y[i] = 0.5f * x * (1.0f + e);
    \\}
    \\
    \\kernel void gelu_bwd(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *dY [[buffer(1)]],
    \\    device float *dX [[buffer(2)]],
    \\    constant uint &count [[buffer(3)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    float t = x * 0.7071067811865475244f;
    \\    float s = (t < 0.0f) ? -1.0f : 1.0f;
    \\    float ax = abs(t);
    \\    float u = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float poly = u * (0.254829592f + u * (-0.284496736f + u * (1.421413741f + u * (-1.453152027f + u * 1.061405429f))));
    \\    float e = s * (1.0f - poly * exp(-ax * ax));
    \\    float cdf = 0.5f * (1.0f + e);
    \\    float pdf = 0.3989422804014326779f * exp(-0.5f * x * x);
    \\    dX[i] = dY[i] * (cdf + x * pdf);
    \\}
    \\
    \\kernel void rms_norm_bwd(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *W [[buffer(1)]],
    \\    device const float *inv_rms [[buffer(2)]],
    \\    device const float *dY [[buffer(3)]],
    \\    device float *dX [[buffer(4)]],
    \\    constant NormParams &p [[buffer(5)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg_size [[threads_per_threadgroup]]
    \\) {
    \\    if (row >= p.rows) return;
    \\    device const float *xr = X + row * p.dim;
    \\    device const float *dyr = dY + row * p.dim;
    \\    device float *dxr = dX + row * p.dim;
    \\    float r = inv_rms[row];
    \\    float acc = 0.0f;
    \\    for (uint j = tid; j < p.dim; j += tg_size) {
    \\        acc = fma(dyr[j] * W[j], xr[j], acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    threadgroup float scratch[8];
    \\    if ((tid & 31) == 0) scratch[tid >> 5] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float dot_gx = 0.0f;
    \\    uint nw = tg_size >> 5;
    \\    for (uint w = 0; w < nw; ++w) dot_gx += scratch[w];
    \\    float coeff = dot_gx / float(p.dim) * r * r;
    \\    for (uint j = tid; j < p.dim; j += tg_size) {
    \\        dxr[j] = r * (dyr[j] * W[j] - coeff * xr[j]);
    \\    }
    \\}
    \\
    \\kernel void add_vec(
    \\    device const float *A [[buffer(0)]],
    \\    device const float *B [[buffer(1)]],
    \\    device float *Out [[buffer(2)]],
    \\    constant uint &count [[buffer(3)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= count) return;
    \\    Out[i] = A[i] + B[i];
    \\}
    \\
    \\kernel void add_bias_row(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *Bias [[buffer(1)]],
    \\    device float *Out [[buffer(2)]],
    \\    constant NormParams &p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid.x >= p.dim || gid.y >= p.rows) return;
    \\    uint idx = gid.y * p.dim + gid.x;
    \\    Out[idx] = X[idx] + Bias[gid.x];
    \\}
    \\
    \\kernel void orb_attn_gates(
    \\    device const float *Efeat [[buffer(0)]],
    \\    device const float *Wr [[buffer(1)]],
    \\    device const float *Br [[buffer(2)]],
    \\    device const float *Ws [[buffer(3)]],
    \\    device const float *Bs [[buffer(4)]],
    \\    device const float *Env [[buffer(5)]],
    \\    device float *Rsig [[buffer(6)]],
    \\    device float *Ssig [[buffer(7)]],
    \\    device float *Rattn [[buffer(8)]],
    \\    device float *Sattn [[buffer(9)]],
    \\    constant GraphDimParams &p [[buffer(10)]],
    \\    uint e [[thread_position_in_grid]]
    \\) {
    \\    if (e >= p.n_edges) return;
    \\    device const float *er = Efeat + e * p.dim;
    \\    float lr = Br[0];
    \\    float ls = Bs[0];
    \\    for (uint k = 0; k < p.dim; ++k) {
    \\        float ev = er[k];
    \\        lr = fma(ev, Wr[k], lr);
    \\        ls = fma(ev, Ws[k], ls);
    \\    }
    \\    float sr = 1.0f / (1.0f + exp(-lr));
    \\    float ss = 1.0f / (1.0f + exp(-ls));
    \\    float evc = Env[e];
    \\    Rsig[e] = sr;
    \\    Ssig[e] = ss;
    \\    Rattn[e] = sr * evc;
    \\    Sattn[e] = ss * evc;
    \\}
    \\
    \\kernel void orb_edge_concat3(
    \\    device const float *Efeat [[buffer(0)]],
    \\    device const float *H [[buffer(1)]],
    \\    device const uint *Senders [[buffer(2)]],
    \\    device const uint *Receivers [[buffer(3)]],
    \\    device float *Out [[buffer(4)]],
    \\    constant GraphDimParams &p [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint k = gid.x;
    \\    uint e = gid.y;
    \\    if (k >= p.dim || e >= p.n_edges) return;
    \\    uint s = Senders[e];
    \\    uint t = Receivers[e];
    \\    uint base = e * 3 * p.dim;
    \\    Out[base + k] = Efeat[e * p.dim + k];
    \\    Out[base + p.dim + k] = H[s * p.dim + k];
    \\    Out[base + 2 * p.dim + k] = H[t * p.dim + k];
    \\}
    \\
    \\// Deterministic zero-atomic CSR gather for recv_agg and send_agg.
    \\kernel void orb_csr_scatter_agg(
    \\    device const float *Eupd [[buffer(0)]],
    \\    device const float *Rattn [[buffer(1)]],
    \\    device const float *Sattn [[buffer(2)]],
    \\    device const uint *RecvPtr [[buffer(3)]],
    \\    device const uint *RecvIdx [[buffer(4)]],
    \\    device const uint *SendPtr [[buffer(5)]],
    \\    device const uint *SendIdx [[buffer(6)]],
    \\    device float *RecvAgg [[buffer(7)]],
    \\    device float *SendAgg [[buffer(8)]],
    \\    constant GraphDimParams &p [[buffer(9)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint k = gid.x;
    \\    uint i = gid.y;
    \\    if (k >= p.dim || i >= p.n_nodes) return;
    \\    float racc = 0.0f;
    \\    uint r0 = RecvPtr[i];
    \\    uint r1 = RecvPtr[i + 1];
    \\    for (uint q = r0; q < r1; ++q) {
    \\        uint e = RecvIdx[q];
    \\        racc = fma(Eupd[e * p.dim + k], Rattn[e], racc);
    \\    }
    \\    RecvAgg[i * p.dim + k] = racc;
    \\    float sacc = 0.0f;
    \\    uint s0 = SendPtr[i];
    \\    uint s1 = SendPtr[i + 1];
    \\    for (uint q = s0; q < s1; ++q) {
    \\        uint e = SendIdx[q];
    \\        sacc = fma(Eupd[e * p.dim + k], Sattn[e], sacc);
    \\    }
    \\    SendAgg[i * p.dim + k] = sacc;
    \\}
    \\
    \\kernel void orb_node_concat3(
    \\    device const float *H [[buffer(0)]],
    \\    device const float *RecvAgg [[buffer(1)]],
    \\    device const float *SendAgg [[buffer(2)]],
    \\    device float *Out [[buffer(3)]],
    \\    constant GraphDimParams &p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint k = gid.x;
    \\    uint i = gid.y;
    \\    if (k >= p.dim || i >= p.n_nodes) return;
    \\    uint base = i * 3 * p.dim;
    \\    Out[base + k] = H[i * p.dim + k];
    \\    Out[base + p.dim + k] = RecvAgg[i * p.dim + k];
    \\    Out[base + 2 * p.dim + k] = SendAgg[i * p.dim + k];
    \\}
    \\
    \\kernel void orb_mean_pool(
    \\    device const float *H [[buffer(0)]],
    \\    device float *Out [[buffer(1)]],
    \\    constant GraphDimParams &p [[buffer(2)]],
    \\    uint k [[thread_position_in_grid]]
    \\) {
    \\    if (k >= p.dim) return;
    \\    float acc = 0.0f;
    \\    for (uint i = 0; i < p.n_nodes; ++i) {
    \\        acc += H[i * p.dim + k];
    \\    }
    \\    Out[k] = (p.n_nodes > 0) ? (acc / float(p.n_nodes)) : 0.0f;
    \\}
    \\
    \\// Backward of recv_agg/send_agg: computes d_e_upd[e, D], d_r_attn[e], d_s_attn[e]
    \\kernel void orb_bwd_e_upd(
    \\    device const float *dNodeCat [[buffer(0)]],
    \\    device const float *dE [[buffer(1)]],
    \\    device const float *Eupd [[buffer(2)]],
    \\    device const float *Rattn [[buffer(3)]],
    \\    device const float *Sattn [[buffer(4)]],
    \\    device const uint *Senders [[buffer(5)]],
    \\    device const uint *Receivers [[buffer(6)]],
    \\    device float *dEupd [[buffer(7)]],
    \\    device float *dRattn [[buffer(8)]],
    \\    device float *dSattn [[buffer(9)]],
    \\    constant GraphDimParams &p [[buffer(10)]],
    \\    uint e [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg_size [[threads_per_threadgroup]]
    \\) {
    \\    if (e >= p.n_edges) return;
    \\    uint s = Senders[e];
    \\    uint t = Receivers[e];
    \\    device const float *d_recv = dNodeCat + t * 3 * p.dim + p.dim;
    \\    device const float *d_send = dNodeCat + s * 3 * p.dim + 2 * p.dim;
    \\    device const float *eu = Eupd + e * p.dim;
    \\    device const float *de_in = dE + e * p.dim;
    \\    device float *deu = dEupd + e * p.dim;
    \\    float ra = Rattn[e];
    \\    float sa = Sattn[e];
    \\    float dra = 0.0f;
    \\    float dsa = 0.0f;
    \\    for (uint k = tid; k < p.dim; k += tg_size) {
    \\        float dr = d_recv[k];
    \\        float ds = d_send[k];
    \\        deu[k] = fma(dr, ra, fma(ds, sa, de_in[k]));
    \\        dra = fma(dr, eu[k], dra);
    \\        dsa = fma(ds, eu[k], dsa);
    \\    }
    \\    dra = simd_sum(dra);
    \\    dsa = simd_sum(dsa);
    \\    threadgroup float sr_buf[8];
    \\    threadgroup float ss_buf[8];
    \\    if ((tid & 31) == 0) {
    \\        sr_buf[tid >> 5] = dra;
    \\        ss_buf[tid >> 5] = dsa;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0) {
    \\        uint nw = tg_size >> 5;
    \\        float tr = 0.0f;
    \\        float ts = 0.0f;
    \\        for (uint w = 0; w < nw; ++w) {
    \\            tr += sr_buf[w];
    \\            ts += ss_buf[w];
    \\        }
    \\        dRattn[e] = tr;
    \\        dSattn[e] = ts;
    \\    }
    \\}
    \\
    \\// Deterministic zero-atomic node gradient accumulation across node_cat + edge_cat CSR gathers.
    \\kernel void orb_bwd_node_accum(
    \\    device const float *dH [[buffer(0)]],
    \\    device const float *dNodeCat [[buffer(1)]],
    \\    device const float *dEdgeCat [[buffer(2)]],
    \\    device const uint *RecvPtr [[buffer(3)]],
    \\    device const uint *RecvIdx [[buffer(4)]],
    \\    device const uint *SendPtr [[buffer(5)]],
    \\    device const uint *SendIdx [[buffer(6)]],
    \\    device float *dHprev [[buffer(7)]],
    \\    constant GraphDimParams &p [[buffer(8)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint k = gid.x;
    \\    uint i = gid.y;
    \\    if (k >= p.dim || i >= p.n_nodes) return;
    \\    float acc = dH[i * p.dim + k] + dNodeCat[i * 3 * p.dim + k];
    \\    uint s0 = SendPtr[i];
    \\    uint s1 = SendPtr[i + 1];
    \\    for (uint q = s0; q < s1; ++q) {
    \\        uint e = SendIdx[q];
    \\        acc += dEdgeCat[e * 3 * p.dim + p.dim + k];
    \\    }
    \\    uint r0 = RecvPtr[i];
    \\    uint r1 = RecvPtr[i + 1];
    \\    for (uint q = r0; q < r1; ++q) {
    \\        uint e = RecvIdx[q];
    \\        acc += dEdgeCat[e * 3 * p.dim + 2 * p.dim + k];
    \\    }
    \\    dHprev[i * p.dim + k] = acc;
    \\}
    \\
    \\// Edge gradient accumulation + attention gate backward -> dEprev and dEnv.
    \\kernel void orb_bwd_edge_accum(
    \\    device const float *dE [[buffer(0)]],
    \\    device const float *dEdgeCat [[buffer(1)]],
    \\    device const float *Rsig [[buffer(2)]],
    \\    device const float *Ssig [[buffer(3)]],
    \\    device const float *dRattn [[buffer(4)]],
    \\    device const float *dSattn [[buffer(5)]],
    \\    device const float *Env [[buffer(6)]],
    \\    device const float *Wr [[buffer(7)]],
    \\    device const float *Ws [[buffer(8)]],
    \\    device float *dEprev [[buffer(9)]],
    \\    device float *dEnv [[buffer(10)]],
    \\    constant GraphDimParams &p [[buffer(11)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint k = gid.x;
    \\    uint e = gid.y;
    \\    if (k >= p.dim || e >= p.n_edges) return;
    \\    float sr = Rsig[e];
    \\    float ss = Ssig[e];
    \\    float dra = dRattn[e];
    \\    float dsa = dSattn[e];
    \\    float evc = Env[e];
    \\    float dlr = dra * evc * sr * (1.0f - sr);
    \\    float dls = dsa * evc * ss * (1.0f - ss);
    \\    uint idx = e * p.dim + k;
    \\    float base = dE[idx] + dEdgeCat[e * 3 * p.dim + k];
    \\    dEprev[idx] = fma(dlr, Wr[k], fma(dls, Ws[k], base));
    \\    if (k == 0) {
    \\        dEnv[e] += dra * sr + dsa * ss;
    \\    }
    \\}
;

pub const Engine = struct {
    dev: Id,
    queue: Id,
    lib: Id,
    p_gemm: Pipeline,
    p_rms_fwd: Pipeline,
    p_rms_bwd: Pipeline,
    p_silu_fwd: Pipeline,
    p_silu_bwd: Pipeline,
    p_gelu_fwd: Pipeline,
    p_gelu_bwd: Pipeline,
    p_add_vec: Pipeline,
    p_add_bias_row: Pipeline,
    p_attn_gates: Pipeline,
    p_edge_concat3: Pipeline,
    p_csr_scatter_agg: Pipeline,
    p_node_concat3: Pipeline,
    p_mean_pool: Pipeline,
    p_bwd_e_upd: Pipeline,
    p_bwd_node_accum: Pipeline,
    p_bwd_edge_accum: Pipeline,
    zero_bias: Buffer,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn open() ?Engine {
        if (comptime !enabled) return null;
        if (load() == null) return null;
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse return null;
        errdefer release(dev);

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse return null;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return null;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(
            send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?,
            sel("init"),
        ) orelse return null;
        defer release(opts);
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);

        const src = nsString(shader_source.ptr) orelse return null;
        var err: ?Id = null;
        const lib = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(
            dev,
            sel("newLibraryWithSource:options:error:"),
            src,
            opts,
            &err,
        ) orelse return null;
        errdefer release(lib);

        const p_gemm = makePipe(dev, lib, "gemm_tiled") orelse return null;
        errdefer p_gemm.deinit();
        const p_rms_fwd = makePipe(dev, lib, "rms_norm_fwd") orelse return null;
        errdefer p_rms_fwd.deinit();
        const p_rms_bwd = makePipe(dev, lib, "rms_norm_bwd") orelse return null;
        errdefer p_rms_bwd.deinit();
        const p_silu_fwd = makePipe(dev, lib, "silu_fwd") orelse return null;
        errdefer p_silu_fwd.deinit();
        const p_silu_bwd = makePipe(dev, lib, "silu_bwd") orelse return null;
        errdefer p_silu_bwd.deinit();
        const p_gelu_fwd = makePipe(dev, lib, "gelu_fwd") orelse return null;
        errdefer p_gelu_fwd.deinit();
        const p_gelu_bwd = makePipe(dev, lib, "gelu_bwd") orelse return null;
        errdefer p_gelu_bwd.deinit();
        const p_add_vec = makePipe(dev, lib, "add_vec") orelse return null;
        errdefer p_add_vec.deinit();
        const p_add_bias_row = makePipe(dev, lib, "add_bias_row") orelse return null;
        errdefer p_add_bias_row.deinit();
        const p_attn_gates = makePipe(dev, lib, "orb_attn_gates") orelse return null;
        errdefer p_attn_gates.deinit();
        const p_edge_concat3 = makePipe(dev, lib, "orb_edge_concat3") orelse return null;
        errdefer p_edge_concat3.deinit();
        const p_csr_scatter_agg = makePipe(dev, lib, "orb_csr_scatter_agg") orelse return null;
        errdefer p_csr_scatter_agg.deinit();
        const p_node_concat3 = makePipe(dev, lib, "orb_node_concat3") orelse return null;
        errdefer p_node_concat3.deinit();
        const p_mean_pool = makePipe(dev, lib, "orb_mean_pool") orelse return null;
        errdefer p_mean_pool.deinit();
        const p_bwd_e_upd = makePipe(dev, lib, "orb_bwd_e_upd") orelse return null;
        errdefer p_bwd_e_upd.deinit();
        const p_bwd_node_accum = makePipe(dev, lib, "orb_bwd_node_accum") orelse return null;
        errdefer p_bwd_node_accum.deinit();
        const p_bwd_edge_accum = makePipe(dev, lib, "orb_bwd_edge_accum") orelse return null;
        errdefer p_bwd_edge_accum.deinit();

        const zb = makeBuf(dev, 4 * 16) orelse return null;
        @memset(zb.ptr[0..zb.len], 0);

        var eng: Engine = .{
            .dev = dev,
            .queue = queue,
            .lib = lib,
            .p_gemm = p_gemm,
            .p_rms_fwd = p_rms_fwd,
            .p_rms_bwd = p_rms_bwd,
            .p_silu_fwd = p_silu_fwd,
            .p_silu_bwd = p_silu_bwd,
            .p_gelu_fwd = p_gelu_fwd,
            .p_gelu_bwd = p_gelu_bwd,
            .p_add_vec = p_add_vec,
            .p_add_bias_row = p_add_bias_row,
            .p_attn_gates = p_attn_gates,
            .p_edge_concat3 = p_edge_concat3,
            .p_csr_scatter_agg = p_csr_scatter_agg,
            .p_node_concat3 = p_node_concat3,
            .p_mean_pool = p_mean_pool,
            .p_bwd_e_upd = p_bwd_e_upd,
            .p_bwd_node_accum = p_bwd_node_accum,
            .p_bwd_edge_accum = p_bwd_edge_accum,
            .zero_bias = zb,
        };
        const dname = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        eng.name_len = @min(dname.len, eng.name_buf.len);
        @memcpy(eng.name_buf[0..eng.name_len], dname[0..eng.name_len]);
        return eng;
    }

    pub fn name(self: *const Engine) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn deinit(self: *Engine) void {
        if (comptime !enabled) return;
        self.zero_bias.deinit();
        self.p_bwd_edge_accum.deinit();
        self.p_bwd_node_accum.deinit();
        self.p_bwd_e_upd.deinit();
        self.p_mean_pool.deinit();
        self.p_node_concat3.deinit();
        self.p_csr_scatter_agg.deinit();
        self.p_edge_concat3.deinit();
        self.p_attn_gates.deinit();
        self.p_add_bias_row.deinit();
        self.p_add_vec.deinit();
        self.p_gelu_bwd.deinit();
        self.p_gelu_fwd.deinit();
        self.p_silu_bwd.deinit();
        self.p_silu_fwd.deinit();
        self.p_rms_bwd.deinit();
        self.p_rms_fwd.deinit();
        self.p_gemm.deinit();
        release(self.lib);
        release(self.queue);
        release(self.dev);
        self.* = undefined;
    }

    fn makePipe(dev: Id, lib: Id, comptime fname: [:0]const u8) ?Pipeline {
        const s = nsString(fname.ptr) orelse return null;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(lib, sel("newFunctionWithName:"), s) orelse return null;
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(
            dev,
            sel("newComputePipelineStateWithFunction:error:"),
            func,
            &err,
        ) orelse return null;
        return .{ .obj = p };
    }

    fn makeBuf(dev: Id, byte_len: usize) ?Buffer {
        const n = @max(byte_len, 16);
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(dev, sel("newBufferWithLength:options:"), n, 0) orelse return null;
        const ptr = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return null;
        };
        return .{ .obj = obj, .ptr = ptr, .len = n };
    }

    pub fn allocBuffer(self: *const Engine, byte_len: usize) !Buffer {
        return makeBuf(self.dev, byte_len) orelse error.MetalOutOfMemory;
    }

    pub fn bufferFromSlice(self: *const Engine, src: []const f32) !Buffer {
        const bytes = std.mem.sliceAsBytes(src);
        const b = try self.allocBuffer(bytes.len);
        if (bytes.len > 0) @memcpy(b.ptr[0..bytes.len], bytes);
        return b;
    }

    pub fn commandBuffer(self: *const Engine) !CommandBuffer {
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBuffer")) orelse return error.MetalCommandFailed;
        return .{ .obj = cb };
    }

    pub fn encodeGemm(
        self: *const Engine,
        enc: Encoder,
        x: Buffer,
        w: Buffer,
        bias: ?Buffer,
        y: Buffer,
        m: usize,
        n: usize,
        k: usize,
        trans_w: bool,
        apply_silu: bool,
    ) void {
        if (m == 0 or n == 0 or k == 0) return;
        const params: GemmParams = .{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
            .apply_silu = if (apply_silu) 1 else 0,
            .trans_w = if (trans_w) 1 else 0,
        };
        enc.setPipeline(self.p_gemm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(bias orelse self.zero_bias, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setBytes(std.mem.asBytes(&params), 4);
        enc.dispatchGroups(
            .{ .width = (n + 31) / 32, .height = (m + 31) / 32 },
            .{ .width = 16, .height = 16 },
        );
    }

    pub fn encodeRmsNormFwd(self: *const Engine, enc: Encoder, x: Buffer, w: Buffer, y: Buffer, inv_rms: Buffer, rows: usize, dim: usize, eps: f32) void {
        if (rows == 0 or dim == 0) return;
        const params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = eps };
        enc.setPipeline(self.p_rms_fwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setBuffer(inv_rms, 0, 3);
        enc.setBytes(std.mem.asBytes(&params), 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = 128 });
    }

    pub fn encodeRmsNormBwd(self: *const Engine, enc: Encoder, x: Buffer, w: Buffer, inv_rms: Buffer, dy: Buffer, dx: Buffer, rows: usize, dim: usize) void {
        if (rows == 0 or dim == 0) return;
        const params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = 0.0 };
        enc.setPipeline(self.p_rms_bwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(inv_rms, 0, 2);
        enc.setBuffer(dy, 0, 3);
        enc.setBuffer(dx, 0, 4);
        enc.setBytes(std.mem.asBytes(&params), 5);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = 128 });
    }

    pub fn encodeSiluFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_silu_fwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBytes(std.mem.asBytes(&c32), 2);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeSiluBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_silu_bwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(dy, 0, 1);
        enc.setBuffer(dx, 0, 2);
        enc.setBytes(std.mem.asBytes(&c32), 3);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeGeluFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_gelu_fwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBytes(std.mem.asBytes(&c32), 2);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeGeluBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_gelu_bwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(dy, 0, 1);
        enc.setBuffer(dx, 0, 2);
        enc.setBytes(std.mem.asBytes(&c32), 3);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeAddVec(self: *const Engine, enc: Encoder, a: Buffer, b: Buffer, out: Buffer, count: usize) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_add_vec);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setBytes(std.mem.asBytes(&c32), 3);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeAddBiasRow(self: *const Engine, enc: Encoder, x: Buffer, bias: Buffer, out: Buffer, rows: usize, dim: usize) void {
        if (rows == 0 or dim == 0) return;
        const params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = 0.0 };
        enc.setPipeline(self.p_add_bias_row);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(bias, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setBytes(std.mem.asBytes(&params), 3);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeAttnGates(
        self: *const Engine,
        enc: Encoder,
        e_feat: Buffer,
        wr: Buffer,
        br: Buffer,
        ws: Buffer,
        bs: Buffer,
        env: Buffer,
        r_sig: Buffer,
        s_sig: Buffer,
        r_attn: Buffer,
        s_attn: Buffer,
        n_edges: usize,
        dim: usize,
    ) void {
        if (n_edges == 0) return;
        const params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        enc.setPipeline(self.p_attn_gates);
        enc.setBuffer(e_feat, 0, 0);
        enc.setBuffer(wr, 0, 1);
        enc.setBuffer(br, 0, 2);
        enc.setBuffer(ws, 0, 3);
        enc.setBuffer(bs, 0, 4);
        enc.setBuffer(env, 0, 5);
        enc.setBuffer(r_sig, 0, 6);
        enc.setBuffer(s_sig, 0, 7);
        enc.setBuffer(r_attn, 0, 8);
        enc.setBuffer(s_attn, 0, 9);
        enc.setBytes(std.mem.asBytes(&params), 10);
        enc.dispatchThreads(.{ .width = n_edges }, .{ .width = 256 });
    }

    pub fn encodeEdgeConcat3(
        self: *const Engine,
        enc: Encoder,
        e_feat: Buffer,
        h: Buffer,
        senders: Buffer,
        receivers: Buffer,
        out: Buffer,
        n_edges: usize,
        dim: usize,
    ) void {
        if (n_edges == 0) return;
        const params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        enc.setPipeline(self.p_edge_concat3);
        enc.setBuffer(e_feat, 0, 0);
        enc.setBuffer(h, 0, 1);
        enc.setBuffer(senders, 0, 2);
        enc.setBuffer(receivers, 0, 3);
        enc.setBuffer(out, 0, 4);
        enc.setBytes(std.mem.asBytes(&params), 5);
        enc.dispatchThreads(.{ .width = dim, .height = n_edges }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeCsrScatterAgg(
        self: *const Engine,
        enc: Encoder,
        e_upd: Buffer,
        r_attn: Buffer,
        s_attn: Buffer,
        recv_ptr: Buffer,
        recv_idx: Buffer,
        send_ptr: Buffer,
        send_idx: Buffer,
        recv_agg: Buffer,
        send_agg: Buffer,
        n_nodes: usize,
        n_edges: usize,
        dim: usize,
    ) void {
        if (n_nodes == 0) return;
        const params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        enc.setPipeline(self.p_csr_scatter_agg);
        enc.setBuffer(e_upd, 0, 0);
        enc.setBuffer(r_attn, 0, 1);
        enc.setBuffer(s_attn, 0, 2);
        enc.setBuffer(recv_ptr, 0, 3);
        enc.setBuffer(recv_idx, 0, 4);
        enc.setBuffer(send_ptr, 0, 5);
        enc.setBuffer(send_idx, 0, 6);
        enc.setBuffer(recv_agg, 0, 7);
        enc.setBuffer(send_agg, 0, 8);
        enc.setBytes(std.mem.asBytes(&params), 9);
        enc.dispatchThreads(.{ .width = dim, .height = n_nodes }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeNodeConcat3(
        self: *const Engine,
        enc: Encoder,
        h: Buffer,
        recv_agg: Buffer,
        send_agg: Buffer,
        out: Buffer,
        n_nodes: usize,
        dim: usize,
    ) void {
        if (n_nodes == 0) return;
        const params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = 0, .dim = @intCast(dim) };
        enc.setPipeline(self.p_node_concat3);
        enc.setBuffer(h, 0, 0);
        enc.setBuffer(recv_agg, 0, 1);
        enc.setBuffer(send_agg, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setBytes(std.mem.asBytes(&params), 4);
        enc.dispatchThreads(.{ .width = dim, .height = n_nodes }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeMeanPool(self: *const Engine, enc: Encoder, h: Buffer, out: Buffer, n_nodes: usize, dim: usize) void {
        if (dim == 0) return;
        const params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = 0, .dim = @intCast(dim) };
        enc.setPipeline(self.p_mean_pool);
        enc.setBuffer(h, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setBytes(std.mem.asBytes(&params), 2);
        enc.dispatchThreads(.{ .width = dim }, .{ .width = 64 });
    }

    pub fn encodeBwdEupd(
        self: *const Engine,
        enc: Encoder,
        d_node_cat: Buffer,
        de: Buffer,
        e_upd: Buffer,
        r_attn: Buffer,
        s_attn: Buffer,
        senders: Buffer,
        receivers: Buffer,
        d_e_upd: Buffer,
        d_r_attn: Buffer,
        d_s_attn: Buffer,
        n_edges: usize,
        dim: usize,
    ) void {
        if (n_edges == 0) return;
        const params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        enc.setPipeline(self.p_bwd_e_upd);
        enc.setBuffer(d_node_cat, 0, 0);
        enc.setBuffer(de, 0, 1);
        enc.setBuffer(e_upd, 0, 2);
        enc.setBuffer(r_attn, 0, 3);
        enc.setBuffer(s_attn, 0, 4);
        enc.setBuffer(senders, 0, 5);
        enc.setBuffer(receivers, 0, 6);
        enc.setBuffer(d_e_upd, 0, 7);
        enc.setBuffer(d_r_attn, 0, 8);
        enc.setBuffer(d_s_attn, 0, 9);
        enc.setBytes(std.mem.asBytes(&params), 10);
        enc.dispatchGroups(.{ .width = n_edges }, .{ .width = 128 });
    }

    pub fn encodeBwdNodeAccum(
        self: *const Engine,
        enc: Encoder,
        dh: Buffer,
        d_node_cat: Buffer,
        d_edge_cat: Buffer,
        recv_ptr: Buffer,
        recv_idx: Buffer,
        send_ptr: Buffer,
        send_idx: Buffer,
        dh_prev: Buffer,
        n_nodes: usize,
        n_edges: usize,
        dim: usize,
    ) void {
        if (n_nodes == 0) return;
        const params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        enc.setPipeline(self.p_bwd_node_accum);
        enc.setBuffer(dh, 0, 0);
        enc.setBuffer(d_node_cat, 0, 1);
        enc.setBuffer(d_edge_cat, 0, 2);
        enc.setBuffer(recv_ptr, 0, 3);
        enc.setBuffer(recv_idx, 0, 4);
        enc.setBuffer(send_ptr, 0, 5);
        enc.setBuffer(send_idx, 0, 6);
        enc.setBuffer(dh_prev, 0, 7);
        enc.setBytes(std.mem.asBytes(&params), 8);
        enc.dispatchThreads(.{ .width = dim, .height = n_nodes }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeBwdEdgeAccum(
        self: *const Engine,
        enc: Encoder,
        de: Buffer,
        d_edge_cat: Buffer,
        r_sig: Buffer,
        s_sig: Buffer,
        d_r_attn: Buffer,
        d_s_attn: Buffer,
        env: Buffer,
        wr: Buffer,
        ws: Buffer,
        de_prev: Buffer,
        d_env: Buffer,
        n_edges: usize,
        dim: usize,
    ) void {
        if (n_edges == 0) return;
        const params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        enc.setPipeline(self.p_bwd_edge_accum);
        enc.setBuffer(de, 0, 0);
        enc.setBuffer(d_edge_cat, 0, 1);
        enc.setBuffer(r_sig, 0, 2);
        enc.setBuffer(s_sig, 0, 3);
        enc.setBuffer(d_r_attn, 0, 4);
        enc.setBuffer(d_s_attn, 0, 5);
        enc.setBuffer(env, 0, 6);
        enc.setBuffer(wr, 0, 7);
        enc.setBuffer(ws, 0, 8);
        enc.setBuffer(de_prev, 0, 9);
        enc.setBuffer(d_env, 0, 10);
        enc.setBytes(std.mem.asBytes(&params), 11);
        enc.dispatchThreads(.{ .width = dim, .height = n_edges }, .{ .width = 32, .height = 8 });
    }

    /// Synchronous helper: run one MLP forward on GPU using unified-memory slices.
    pub fn runLinear(
        self: *const Engine,
        x: Buffer,
        w: Buffer,
        bias: ?Buffer,
        y: Buffer,
        m: usize,
        n: usize,
        k: usize,
        trans_w: bool,
        apply_silu: bool,
    ) !void {
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const cb = try self.commandBuffer();
        const enc = try cb.encoder();
        self.encodeGemm(enc, x, w, bias, y, m, n, k, trans_w, apply_silu);
        enc.end();
        cb.commit();
        try cb.wait();
    }
};

pub const CommandBuffer = struct {
    obj: Id,

    pub fn encoder(self: CommandBuffer) !Encoder {
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(self.obj, sel("computeCommandEncoder")) orelse return error.MetalCommandFailed;
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("commit"));
    }

    pub fn wait(self: CommandBuffer) !void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("waitUntilCompleted"));
        const st = send(fn (Id, Sel) callconv(.c) usize)(self.obj, sel("status"));
        if (st != 4) return error.MetalCommandFailed;
    }
};

pub const Encoder = struct {
    obj: Id,

    pub fn setPipeline(self: Encoder, p: Pipeline) void {
        send(fn (Id, Sel, Id) callconv(.c) void)(self.obj, sel("setComputePipelineState:"), p.obj);
    }

    pub fn setBuffer(self: Encoder, b: Buffer, offset: usize, index: usize) void {
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(self.obj, sel("setBuffer:offset:atIndex:"), b.obj, offset, index);
    }

    pub fn setBytes(self: Encoder, raw: []const u8, index: usize) void {
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(self.obj, sel("setBytes:length:atIndex:"), raw.ptr, raw.len, index);
    }

    pub fn dispatchGroups(self: Encoder, groups: Size, threads: Size) void {
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.obj, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    pub fn dispatchThreads(self: Encoder, n: Size, threads: Size) void {
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.obj, sel("dispatchThreads:threadsPerThreadgroup:"), n, threads);
    }

    pub fn end(self: Encoder) void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("endEncoding"));
    }
};
