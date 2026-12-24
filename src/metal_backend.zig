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

const ScaleParams = extern struct {
    count: u32,
    scale: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const MaceMsgParams = extern struct {
    n_nodes: u32,
    n_edges: u32,
    channels: u32,
    pad: u32 = 0,
};

const MaceLinSkipParams = extern struct {
    n_nodes: u32,
    n_elem: u32,
    channels: u32,
    has_skip: u32,
    inv_avg: f32,
    pad0: u32 = 0,
};

const MaceSymParams = extern struct {
    n_nodes: u32,
    channels: u32,
    n_u1: u32,
    n_u2: u32,
    n_u3: u32,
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
    \\struct ScaleParams {
    \\    uint count;
    \\    float scale;
    \\    uint pad0;
    \\    uint pad1;
    \\};
    \\
    \\struct MaceMsgParams {
    \\    uint n_nodes;
    \\    uint n_edges;
    \\    uint channels;
    \\    uint pad;
    \\};
    \\
    \\struct MaceLinSkipParams {
    \\    uint n_nodes;
    \\    uint n_elem;
    \\    uint channels;
    \\    uint has_skip;
    \\    float inv_avg;
    \\    uint pad0;
    \\};
    \\
    \\struct MaceSymParams {
    \\    uint n_nodes;
    \\    uint channels;
    \\    uint n_u1;
    \\    uint n_u2;
    \\    uint n_u3;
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
    \\
    \\// === MACE / Egret-1S kernels (FP32, fastMathEnabled=false, zero atomics) ===
    \\
    \\kernel void silu_scaled_fwd(
    \\    device const float *X [[buffer(0)]],
    \\    device float *Y [[buffer(1)]],
    \\    constant ScaleParams &p [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= p.count) return;
    \\    float x = X[i];
    \\    Y[i] = (x / (1.0f + exp(-x))) * p.scale;
    \\}
    \\
    \\kernel void silu_scaled_bwd(
    \\    device const float *X [[buffer(0)]],
    \\    device const float *dY [[buffer(1)]],
    \\    device float *dX [[buffer(2)]],
    \\    constant ScaleParams &p [[buffer(3)]],
    \\    uint i [[thread_position_in_grid]]
    \\) {
    \\    if (i >= p.count) return;
    \\    float x = X[i];
    \\    float sig = 1.0f / (1.0f + exp(-x));
    \\    dX[i] = dY[i] * sig * (1.0f + x * (1.0f - sig)) * p.scale;
    \\}
    \\
    \\// Deterministic CSR gather for MACE message passing: msg[t, mf, c] = sum_{e: recv=t} h_up[s, c] * tp_w[e, l, c] * sh[e, mf]
    \\kernel void mace_msg_fwd(
    \\    device const float *Hup [[buffer(0)]],
    \\    device const float *TpW [[buffer(1)]],
    \\    device const float *Sh [[buffer(2)]],
    \\    device const uint *Senders [[buffer(3)]],
    \\    device const uint *RecvPtr [[buffer(4)]],
    \\    device const uint *RecvIdx [[buffer(5)]],
    \\    device float *Msg [[buffer(6)]],
    \\    constant MaceMsgParams &p [[buffer(7)]],
    \\    uint3 gid [[thread_position_in_grid]]
    \\) {
    \\    uint c = gid.x;
    \\    uint mf = gid.y;
    \\    uint t = gid.z;
    \\    if (c >= p.channels || mf >= 16 || t >= p.n_nodes) return;
    \\    uint l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\    float acc = 0.0f;
    \\    uint r0 = RecvPtr[t];
    \\    uint r1 = RecvPtr[t + 1];
    \\    for (uint q = r0; q < r1; ++q) {
    \\        uint e = RecvIdx[q];
    \\        uint s = Senders[e];
    \\        acc = fma(Hup[s * p.channels + c] * TpW[(e * 4 + l_deg) * p.channels + c], Sh[e * 16 + mf], acc);
    \\    }
    \\    Msg[(t * 16 + mf) * p.channels + c] = acc;
    \\}
    \\
    \\// Block-diagonal linear/avg_num_neighbors + optional layer-0 species skip_tp
    \\kernel void mace_linear_skip_fwd(
    \\    device const float *Msg [[buffer(0)]],
    \\    device const float *Lin [[buffer(1)]],
    \\    device const float *Skip [[buffer(2)]],
    \\    device const uint *TypeIdx [[buffer(3)]],
    \\    device float *Aout [[buffer(4)]],
    \\    constant MaceLinSkipParams &p [[buffer(5)]],
    \\    uint3 gid [[thread_position_in_grid]]
    \\) {
    \\    uint co = gid.x;
    \\    uint mf = gid.y;
    \\    uint i = gid.z;
    \\    uint C = p.channels;
    \\    if (co >= C || mf >= 16 || i >= p.n_nodes) return;
    \\    uint l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\    device const float *src = Msg + (i * 16 + mf) * C;
    \\    if (p.has_skip == 0) {
    \\        device const float *wr = Lin + (l_deg * C + co) * C;
    \\        float s = 0.0f;
    \\        for (uint ci = 0; ci < C; ++ci) s = fma(wr[ci], src[ci], s);
    \\        Aout[(i * 16 + mf) * C + co] = s * p.inv_avg;
    \\    } else {
    \\        uint z = TypeIdx[i];
    \\        device const float *lw = Lin + l_deg * C * C;
    \\        device const float *sw = Skip + ((l_deg * p.n_elem + z) * C + co) * C;
    \\        float acc = 0.0f;
    \\        for (uint k = 0; k < C; ++k) {
    \\            float mid = 0.0f;
    \\            device const float *lr = lw + k * C;
    \\            for (uint ci = 0; ci < C; ++ci) mid = fma(lr[ci], src[ci], mid);
    \\            acc = fma(sw[k], mid * p.inv_avg, acc);
    \\        }
    \\        Aout[(i * 16 + mf) * C + co] = acc;
    \\    }
    \\}
    \\
    \\// Sparse COO symmetric contraction (correlation=3, max_L=0)
    \\// Each entry packs (m1, m2, m3, k) into uint4.
    \\kernel void mace_sym_contract_fwd(
    \\    device const float *Abasis [[buffer(0)]],
    \\    device const uint *TypeIdx [[buffer(1)]],
    \\    device const float *W1 [[buffer(2)]],
    \\    device const float *W2 [[buffer(3)]],
    \\    device const float *W3 [[buffer(4)]],
    \\    device const uint4 *U1Idx [[buffer(5)]],
    \\    device const float *U1Val [[buffer(6)]],
    \\    device const uint4 *U2Idx [[buffer(7)]],
    \\    device const float *U2Val [[buffer(8)]],
    \\    device const uint4 *U3Idx [[buffer(9)]],
    \\    device const float *U3Val [[buffer(10)]],
    \\    device float *Out [[buffer(11)]],
    \\    constant MaceSymParams &p [[buffer(12)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint c = gid.x;
    \\    uint i = gid.y;
    \\    uint C = p.channels;
    \\    if (c >= C || i >= p.n_nodes) return;
    \\    uint z = TypeIdx[i];
    \\    device const float *ab = Abasis + i * 16 * C + c;
    \\    device const float *w1z = W1 + z * 1 * C + c;
    \\    device const float *w2z = W2 + z * 4 * C + c;
    \\    device const float *w3z = W3 + z * 23 * C + c;
    \\    float acc = 0.0f;
    \\    for (uint u = 0; u < p.n_u1; ++u) {
    \\        uint4 idx = U1Idx[u];
    \\        acc = fma(U1Val[u] * w1z[idx.y * C], ab[idx.x * C], acc);
    \\    }
    \\    for (uint u = 0; u < p.n_u2; ++u) {
    \\        uint4 idx = U2Idx[u];
    \\        acc = fma(U2Val[u] * w2z[idx.z * C] * ab[idx.x * C], ab[idx.y * C], acc);
    \\    }
    \\    for (uint u = 0; u < p.n_u3; ++u) {
    \\        uint4 idx = U3Idx[u];
    \\        float m12 = ab[idx.x * C] * ab[idx.y * C];
    \\        acc = fma(U3Val[u] * w3z[idx.w * C] * m12, ab[idx.z * C], acc);
    \\    }
    \\    Out[i * C + c] = acc;
    \\}
    \\
    \\kernel void mace_sym_contract_bwd(
    \\    device const float *Abasis [[buffer(0)]],
    \\    device const float *gProd [[buffer(1)]],
    \\    device const uint *TypeIdx [[buffer(2)]],
    \\    device const float *W1 [[buffer(3)]],
    \\    device const float *W2 [[buffer(4)]],
    \\    device const float *W3 [[buffer(5)]],
    \\    device const uint4 *U1Idx [[buffer(6)]],
    \\    device const float *U1Val [[buffer(7)]],
    \\    device const uint4 *U2Idx [[buffer(8)]],
    \\    device const float *U2Val [[buffer(9)]],
    \\    device const uint4 *U3Idx [[buffer(10)]],
    \\    device const float *U3Val [[buffer(11)]],
    \\    device float *gAbasis [[buffer(12)]],
    \\    constant MaceSymParams &p [[buffer(13)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint c = gid.x;
    \\    uint i = gid.y;
    \\    uint C = p.channels;
    \\    if (c >= C || i >= p.n_nodes) return;
    \\    uint z = TypeIdx[i];
    \\    device const float *ab = Abasis + i * 16 * C + c;
    \\    device const float *w1z = W1 + z * 1 * C + c;
    \\    device const float *w2z = W2 + z * 4 * C + c;
    \\    device const float *w3z = W3 + z * 23 * C + c;
    \\    float gp = gProd[i * C + c];
    \\    float local_g[16];
    \\    for (uint m = 0; m < 16; ++m) local_g[m] = 0.0f;
    \\    for (uint u = 0; u < p.n_u1; ++u) {
    \\        uint4 idx = U1Idx[u];
    \\        local_g[idx.x] = fma(U1Val[u] * w1z[idx.y * C], gp, local_g[idx.x]);
    \\    }
    \\    for (uint u = 0; u < p.n_u2; ++u) {
    \\        uint4 idx = U2Idx[u];
    \\        float gw = U2Val[u] * w2z[idx.z * C] * gp;
    \\        local_g[idx.x] = fma(gw, ab[idx.y * C], local_g[idx.x]);
    \\        local_g[idx.y] = fma(gw, ab[idx.x * C], local_g[idx.y]);
    \\    }
    \\    for (uint u = 0; u < p.n_u3; ++u) {
    \\        uint4 idx = U3Idx[u];
    \\        float gw = U3Val[u] * w3z[idx.w * C] * gp;
    \\        float a1 = ab[idx.x * C];
    \\        float a2 = ab[idx.y * C];
    \\        float a3 = ab[idx.z * C];
    \\        local_g[idx.x] = fma(gw, a2 * a3, local_g[idx.x]);
    \\        local_g[idx.y] = fma(gw, a1 * a3, local_g[idx.y]);
    \\        local_g[idx.z] = fma(gw, a1 * a2, local_g[idx.z]);
    \\    }
    \\    device float *dst = gAbasis + i * 16 * C + c;
    \\    for (uint m = 0; m < 16; ++m) dst[m * C] = local_g[m];
    \\}
    \\
    \\kernel void mace_linear_skip_bwd(
    \\    device const float *gA [[buffer(0)]],
    \\    device const float *Lin [[buffer(1)]],
    \\    device const float *Skip [[buffer(2)]],
    \\    device const uint *TypeIdx [[buffer(3)]],
    \\    device float *gMsg [[buffer(4)]],
    \\    constant MaceLinSkipParams &p [[buffer(5)]],
    \\    uint3 gid [[thread_position_in_grid]]
    \\) {
    \\    uint ci = gid.x;
    \\    uint mf = gid.y;
    \\    uint i = gid.z;
    \\    uint C = p.channels;
    \\    if (ci >= C || mf >= 16 || i >= p.n_nodes) return;
    \\    uint l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\    device const float *src = gA + (i * 16 + mf) * C;
    \\    if (p.has_skip == 0) {
    \\        device const float *lw = Lin + l_deg * C * C;
    \\        float s = 0.0f;
    \\        for (uint co = 0; co < C; ++co) s = fma(lw[co * C + ci], src[co], s);
    \\        gMsg[(i * 16 + mf) * C + ci] = s * p.inv_avg;
    \\    } else {
    \\        uint z = TypeIdx[i];
    \\        device const float *lw = Lin + l_deg * C * C;
    \\        device const float *sw = Skip + (l_deg * p.n_elem + z) * C * C;
    \\        float acc = 0.0f;
    \\        for (uint k = 0; k < C; ++k) {
    \\            float gm = 0.0f;
    \\            for (uint co = 0; co < C; ++co) gm = fma(sw[co * C + k], src[co], gm);
    \\            acc = fma(lw[k * C + ci], gm * p.inv_avg, acc);
    \\        }
    \\        gMsg[(i * 16 + mf) * C + ci] = acc;
    \\    }
    \\}
    \\
    \\kernel void mace_msg_bwd_edge(
    \\    device const float *gMsg [[buffer(0)]],
    \\    device const float *Hup [[buffer(1)]],
    \\    device const float *TpW [[buffer(2)]],
    \\    device const float *Sh [[buffer(3)]],
    \\    device const uint *Senders [[buffer(4)]],
    \\    device const uint *Receivers [[buffer(5)]],
    \\    device float *gTpW [[buffer(6)]],
    \\    device float *gSh [[buffer(7)]],
    \\    constant MaceMsgParams &p [[buffer(8)]],
    \\    uint e [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg_size [[threads_per_threadgroup]]
    \\) {
    \\    if (e >= p.n_edges) return;
    \\    uint C = p.channels;
    \\    uint s = Senders[e];
    \\    uint t = Receivers[e];
    \\    device const float *hs = Hup + s * C;
    \\    device const float *tw = TpW + e * 4 * C;
    \\    device const float *sh = Sh + e * 16;
    \\    device float *gtw = gTpW + e * 4 * C;
    \\    for (uint l_deg = 0; l_deg < 4; ++l_deg) {
    \\        uint off = (l_deg == 0) ? 0 : ((l_deg == 1) ? 1 : ((l_deg == 2) ? 4 : 9));
    \\        uint cnt = 2 * l_deg + 1;
    \\        for (uint c = tid; c < C; c += tg_size) {
    \\            float gtw_acc = 0.0f;
    \\            float hc = hs[c];
    \\            for (uint mi = 0; mi < cnt; ++mi) {
    \\                uint mf = off + mi;
    \\                gtw_acc = fma(gMsg[(t * 16 + mf) * C + c] * sh[mf], hc, gtw_acc);
    \\            }
    \\            gtw[l_deg * C + c] = gtw_acc;
    \\        }
    \\    }
    \\    // Accumulate gSh[e, mf] across channels
    \\    for (uint mf = 0; mf < 16; ++mf) {
    \\        uint l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\        float acc = 0.0f;
    \\        for (uint c = tid; c < C; c += tg_size) {
    \\            acc = fma(gMsg[(t * 16 + mf) * C + c], hs[c] * tw[l_deg * C + c], acc);
    \\        }
    \\        acc = simd_sum(acc);
    \\        threadgroup float scratch[8];
    \\        if ((tid & 31) == 0) scratch[tid >> 5] = acc;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (tid == 0) {
    \\            uint nw = tg_size >> 5;
    \\            float total = 0.0f;
    \\            for (uint w = 0; w < nw; ++w) total += scratch[w];
    \\            gSh[e * 16 + mf] += total;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\}
    \\
    \\kernel void mace_msg_bwd_node(
    \\    device const float *gMsg [[buffer(0)]],
    \\    device const float *TpW [[buffer(1)]],
    \\    device const float *Sh [[buffer(2)]],
    \\    device const uint *Receivers [[buffer(3)]],
    \\    device const uint *SendPtr [[buffer(4)]],
    \\    device const uint *SendIdx [[buffer(5)]],
    \\    device float *gHup [[buffer(6)]],
    \\    constant MaceMsgParams &p [[buffer(7)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint c = gid.x;
    \\    uint s = gid.y;
    \\    uint C = p.channels;
    \\    if (c >= C || s >= p.n_nodes) return;
    \\    float acc = 0.0f;
    \\    uint s0 = SendPtr[s];
    \\    uint s1 = SendPtr[s + 1];
    \\    for (uint q = s0; q < s1; ++q) {
    \\        uint e = SendIdx[q];
    \\        uint t = Receivers[e];
    \\        for (uint l_deg = 0; l_deg < 4; ++l_deg) {
    \\            uint off = (l_deg == 0) ? 0 : ((l_deg == 1) ? 1 : ((l_deg == 2) ? 4 : 9));
    \\            uint cnt = 2 * l_deg + 1;
    \\            float tw = TpW[(e * 4 + l_deg) * C + c];
    \\            for (uint mi = 0; mi < cnt; ++mi) {
    \\                uint mf = off + mi;
    \\                acc = fma(gMsg[(t * 16 + mf) * C + c] * Sh[e * 16 + mf], tw, acc);
    \\            }
    \\        }
    \\    }
    \\    gHup[s * C + c] = acc;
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
    p_silu_scaled_fwd: Pipeline,
    p_silu_scaled_bwd: Pipeline,
    p_mace_msg_fwd: Pipeline,
    p_mace_lin_skip_fwd: Pipeline,
    p_mace_sym_fwd: Pipeline,
    p_mace_sym_bwd: Pipeline,
    p_mace_lin_skip_bwd: Pipeline,
    p_mace_msg_bwd_edge: Pipeline,
    p_mace_msg_bwd_node: Pipeline,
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
        const p_silu_scaled_fwd = makePipe(dev, lib, "silu_scaled_fwd") orelse return null;
        errdefer p_silu_scaled_fwd.deinit();
        const p_silu_scaled_bwd = makePipe(dev, lib, "silu_scaled_bwd") orelse return null;
        errdefer p_silu_scaled_bwd.deinit();
        const p_mace_msg_fwd = makePipe(dev, lib, "mace_msg_fwd") orelse return null;
        errdefer p_mace_msg_fwd.deinit();
        const p_mace_lin_skip_fwd = makePipe(dev, lib, "mace_linear_skip_fwd") orelse return null;
        errdefer p_mace_lin_skip_fwd.deinit();
        const p_mace_sym_fwd = makePipe(dev, lib, "mace_sym_contract_fwd") orelse return null;
        errdefer p_mace_sym_fwd.deinit();
        const p_mace_sym_bwd = makePipe(dev, lib, "mace_sym_contract_bwd") orelse return null;
        errdefer p_mace_sym_bwd.deinit();
        const p_mace_lin_skip_bwd = makePipe(dev, lib, "mace_linear_skip_bwd") orelse return null;
        errdefer p_mace_lin_skip_bwd.deinit();
        const p_mace_msg_bwd_edge = makePipe(dev, lib, "mace_msg_bwd_edge") orelse return null;
        errdefer p_mace_msg_bwd_edge.deinit();
        const p_mace_msg_bwd_node = makePipe(dev, lib, "mace_msg_bwd_node") orelse return null;
        errdefer p_mace_msg_bwd_node.deinit();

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
            .p_silu_scaled_fwd = p_silu_scaled_fwd,
            .p_silu_scaled_bwd = p_silu_scaled_bwd,
            .p_mace_msg_fwd = p_mace_msg_fwd,
            .p_mace_lin_skip_fwd = p_mace_lin_skip_fwd,
            .p_mace_sym_fwd = p_mace_sym_fwd,
            .p_mace_sym_bwd = p_mace_sym_bwd,
            .p_mace_lin_skip_bwd = p_mace_lin_skip_bwd,
            .p_mace_msg_bwd_edge = p_mace_msg_bwd_edge,
            .p_mace_msg_bwd_node = p_mace_msg_bwd_node,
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
        self.p_mace_msg_bwd_node.deinit();
        self.p_mace_msg_bwd_edge.deinit();
        self.p_mace_lin_skip_bwd.deinit();
        self.p_mace_sym_bwd.deinit();
        self.p_mace_sym_fwd.deinit();
        self.p_mace_lin_skip_fwd.deinit();
        self.p_mace_msg_fwd.deinit();
        self.p_silu_scaled_bwd.deinit();
        self.p_silu_scaled_fwd.deinit();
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

    pub fn bufferFromRaw(self: *const Engine, bytes: []const u8) !Buffer {
        const b = try self.allocBuffer(bytes.len);
        if (bytes.len > 0) @memcpy(b.ptr[0..bytes.len], bytes);
        return b;
    }

    pub fn encodeSiluScaledFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize, scale: f32) void {
        if (count == 0) return;
        const p: ScaleParams = .{ .count = @intCast(count), .scale = scale };
        enc.setPipeline(self.p_silu_scaled_fwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBytes(std.mem.asBytes(&p), 2);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeSiluScaledBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize, scale: f32) void {
        if (count == 0) return;
        const p: ScaleParams = .{ .count = @intCast(count), .scale = scale };
        enc.setPipeline(self.p_silu_scaled_bwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(dy, 0, 1);
        enc.setBuffer(dx, 0, 2);
        enc.setBytes(std.mem.asBytes(&p), 3);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeMaceMsgFwd(self: *const Engine, enc: Encoder, h_up: Buffer, tp_w: Buffer, sh: Buffer, senders: Buffer, recv_ptr: Buffer, recv_idx: Buffer, msg: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        if (n_nodes == 0) return;
        const p: MaceMsgParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .channels = @intCast(channels) };
        enc.setPipeline(self.p_mace_msg_fwd);
        enc.setBuffer(h_up, 0, 0);
        enc.setBuffer(tp_w, 0, 1);
        enc.setBuffer(sh, 0, 2);
        enc.setBuffer(senders, 0, 3);
        enc.setBuffer(recv_ptr, 0, 4);
        enc.setBuffer(recv_idx, 0, 5);
        enc.setBuffer(msg, 0, 6);
        enc.setBytes(std.mem.asBytes(&p), 7);
        enc.dispatchThreads(.{ .width = channels, .height = 16, .depth = n_nodes }, .{ .width = 32, .height = 4, .depth = 2 });
    }

    pub fn encodeMaceLinSkipFwd(self: *const Engine, enc: Encoder, msg: Buffer, lin: Buffer, skip: Buffer, type_idx: Buffer, a_out: Buffer, n_nodes: usize, n_elem: usize, channels: usize, has_skip: bool, inv_avg: f32) void {
        if (n_nodes == 0) return;
        const p: MaceLinSkipParams = .{ .n_nodes = @intCast(n_nodes), .n_elem = @intCast(n_elem), .channels = @intCast(channels), .has_skip = if (has_skip) 1 else 0, .inv_avg = inv_avg };
        enc.setPipeline(self.p_mace_lin_skip_fwd);
        enc.setBuffer(msg, 0, 0);
        enc.setBuffer(lin, 0, 1);
        enc.setBuffer(skip, 0, 2);
        enc.setBuffer(type_idx, 0, 3);
        enc.setBuffer(a_out, 0, 4);
        enc.setBytes(std.mem.asBytes(&p), 5);
        enc.dispatchThreads(.{ .width = channels, .height = 16, .depth = n_nodes }, .{ .width = 32, .height = 4, .depth = 2 });
    }

    pub fn encodeMaceSymFwd(self: *const Engine, enc: Encoder, a_basis: Buffer, type_idx: Buffer, w1: Buffer, w2: Buffer, w3: Buffer, u1i: Buffer, u1v: Buffer, u2i: Buffer, u2v: Buffer, u3i: Buffer, u3v: Buffer, out: Buffer, n_nodes: usize, channels: usize, n_u1: usize, n_u2: usize, n_u3: usize) void {
        if (n_nodes == 0) return;
        const p: MaceSymParams = .{ .n_nodes = @intCast(n_nodes), .channels = @intCast(channels), .n_u1 = @intCast(n_u1), .n_u2 = @intCast(n_u2), .n_u3 = @intCast(n_u3) };
        enc.setPipeline(self.p_mace_sym_fwd);
        enc.setBuffer(a_basis, 0, 0);
        enc.setBuffer(type_idx, 0, 1);
        enc.setBuffer(w1, 0, 2);
        enc.setBuffer(w2, 0, 3);
        enc.setBuffer(w3, 0, 4);
        enc.setBuffer(u1i, 0, 5);
        enc.setBuffer(u1v, 0, 6);
        enc.setBuffer(u2i, 0, 7);
        enc.setBuffer(u2v, 0, 8);
        enc.setBuffer(u3i, 0, 9);
        enc.setBuffer(u3v, 0, 10);
        enc.setBuffer(out, 0, 11);
        enc.setBytes(std.mem.asBytes(&p), 12);
        enc.dispatchThreads(.{ .width = channels, .height = n_nodes }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeMaceSymBwd(self: *const Engine, enc: Encoder, a_basis: Buffer, g_prod: Buffer, type_idx: Buffer, w1: Buffer, w2: Buffer, w3: Buffer, u1i: Buffer, u1v: Buffer, u2i: Buffer, u2v: Buffer, u3i: Buffer, u3v: Buffer, g_abasis: Buffer, n_nodes: usize, channels: usize, n_u1: usize, n_u2: usize, n_u3: usize) void {
        if (n_nodes == 0) return;
        const p: MaceSymParams = .{ .n_nodes = @intCast(n_nodes), .channels = @intCast(channels), .n_u1 = @intCast(n_u1), .n_u2 = @intCast(n_u2), .n_u3 = @intCast(n_u3) };
        enc.setPipeline(self.p_mace_sym_bwd);
        enc.setBuffer(a_basis, 0, 0);
        enc.setBuffer(g_prod, 0, 1);
        enc.setBuffer(type_idx, 0, 2);
        enc.setBuffer(w1, 0, 3);
        enc.setBuffer(w2, 0, 4);
        enc.setBuffer(w3, 0, 5);
        enc.setBuffer(u1i, 0, 6);
        enc.setBuffer(u1v, 0, 7);
        enc.setBuffer(u2i, 0, 8);
        enc.setBuffer(u2v, 0, 9);
        enc.setBuffer(u3i, 0, 10);
        enc.setBuffer(u3v, 0, 11);
        enc.setBuffer(g_abasis, 0, 12);
        enc.setBytes(std.mem.asBytes(&p), 13);
        enc.dispatchThreads(.{ .width = channels, .height = n_nodes }, .{ .width = 32, .height = 8 });
    }

    pub fn encodeMaceLinSkipBwd(self: *const Engine, enc: Encoder, g_a: Buffer, lin: Buffer, skip: Buffer, type_idx: Buffer, g_msg: Buffer, n_nodes: usize, n_elem: usize, channels: usize, has_skip: bool, inv_avg: f32) void {
        if (n_nodes == 0) return;
        const p: MaceLinSkipParams = .{ .n_nodes = @intCast(n_nodes), .n_elem = @intCast(n_elem), .channels = @intCast(channels), .has_skip = if (has_skip) 1 else 0, .inv_avg = inv_avg };
        enc.setPipeline(self.p_mace_lin_skip_bwd);
        enc.setBuffer(g_a, 0, 0);
        enc.setBuffer(lin, 0, 1);
        enc.setBuffer(skip, 0, 2);
        enc.setBuffer(type_idx, 0, 3);
        enc.setBuffer(g_msg, 0, 4);
        enc.setBytes(std.mem.asBytes(&p), 5);
        enc.dispatchThreads(.{ .width = channels, .height = 16, .depth = n_nodes }, .{ .width = 32, .height = 4, .depth = 2 });
    }

    pub fn encodeMaceMsgBwdEdge(self: *const Engine, enc: Encoder, g_msg: Buffer, h_up: Buffer, tp_w: Buffer, sh: Buffer, senders: Buffer, receivers: Buffer, g_tp_w: Buffer, g_sh: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        if (n_edges == 0) return;
        const p: MaceMsgParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .channels = @intCast(channels) };
        enc.setPipeline(self.p_mace_msg_bwd_edge);
        enc.setBuffer(g_msg, 0, 0);
        enc.setBuffer(h_up, 0, 1);
        enc.setBuffer(tp_w, 0, 2);
        enc.setBuffer(sh, 0, 3);
        enc.setBuffer(senders, 0, 4);
        enc.setBuffer(receivers, 0, 5);
        enc.setBuffer(g_tp_w, 0, 6);
        enc.setBuffer(g_sh, 0, 7);
        enc.setBytes(std.mem.asBytes(&p), 8);
        enc.dispatchGroups(.{ .width = n_edges }, .{ .width = 96 });
    }

    pub fn encodeMaceMsgBwdNode(self: *const Engine, enc: Encoder, g_msg: Buffer, tp_w: Buffer, sh: Buffer, receivers: Buffer, send_ptr: Buffer, send_idx: Buffer, g_h_up: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        if (n_nodes == 0) return;
        const p: MaceMsgParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .channels = @intCast(channels) };
        enc.setPipeline(self.p_mace_msg_bwd_node);
        enc.setBuffer(g_msg, 0, 0);
        enc.setBuffer(tp_w, 0, 1);
        enc.setBuffer(sh, 0, 2);
        enc.setBuffer(receivers, 0, 3);
        enc.setBuffer(send_ptr, 0, 4);
        enc.setBuffer(send_idx, 0, 5);
        enc.setBuffer(g_h_up, 0, 6);
        enc.setBytes(std.mem.asBytes(&p), 7);
        enc.dispatchThreads(.{ .width = channels, .height = n_nodes }, .{ .width = 32, .height = 8 });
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
