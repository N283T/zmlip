//! Self-contained Apple Metal GPU backend for `zmlip` via Objective-C runtime
//! (`dlopen` + `objc_msgSend`). Requires no Xcode SDK or extra link flags.
//!
//! Uses `fastMathEnabled = false` and IEEE FP32 tiled GEMM kernels so Metal vs
//! CPU parity stays well below `1e-4` across energies and conservative forces.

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
    \\        // Load 2 rows of A per thread (16*2 = 32 rows, 16 cols)
    \\        uint kr = k0 + tx;
    \\        As[ty * 2 + 0][tx] = (r0 + 0 < p.m && kr < p.k) ? X[(r0 + 0) * p.k + kr] : 0.0f;
    \\        As[ty * 2 + 1][tx] = (r0 + 1 < p.m && kr < p.k) ? X[(r0 + 1) * p.k + kr] : 0.0f;
    \\
    \\        // Load 2 cols of B per thread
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

    pub fn encodeRmsNormFwd(
        self: *const Engine,
        enc: Encoder,
        x: Buffer,
        w: Buffer,
        y: Buffer,
        inv_rms: Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) void {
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

    pub fn encodeRmsNormBwd(
        self: *const Engine,
        enc: Encoder,
        x: Buffer,
        w: Buffer,
        inv_rms: Buffer,
        dy: Buffer,
        dx: Buffer,
        rows: usize,
        dim: usize,
    ) void {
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

    pub fn encodeSiluFwd(
        self: *const Engine,
        enc: Encoder,
        x: Buffer,
        y: Buffer,
        count: usize,
    ) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_silu_fwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBytes(std.mem.asBytes(&c32), 2);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
    }

    pub fn encodeSiluBwd(
        self: *const Engine,
        enc: Encoder,
        x: Buffer,
        dy: Buffer,
        dx: Buffer,
        count: usize,
    ) void {
        if (count == 0) return;
        const c32: u32 = @intCast(count);
        enc.setPipeline(self.p_silu_bwd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(dy, 0, 1);
        enc.setBuffer(dx, 0, 2);
        enc.setBytes(std.mem.asBytes(&c32), 3);
        enc.dispatchThreads(.{ .width = count }, .{ .width = 256 });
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
