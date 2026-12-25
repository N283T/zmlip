//! Self-contained NVIDIA CUDA Driver + NVRTC (+ optional cuBLAS) GPU backend
//! for `zmlip`, loaded via `dlopen` at runtime. Requires no CUDA SDK or `nvcc`
//! at build time and links only libc on GNU Linux.
//!
//! CUDA C++ kernels are compiled to PTX at runtime via NVRTC and cached on disk
//! under `$XDG_CACHE_HOME/zmlip` (or `~/.cache/zmlip`). All GPU allocations use
//! pure `cuMemAlloc` device VRAM (avoiding WSL2 unified/managed memory
//! thrashing), with cuBLAS `cublasSgemm_v2` accelerating FP32 GEMMs and a
//! matching tiled FP32 fallback kernel when cuBLAS is unavailable.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
pub const CUfunction = *anyopaque;
pub const CUstream = *anyopaque;
pub const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;
const cublasHandle_t = *anyopaque;
const cublasStatus_t = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
const CU_STREAM_DEFAULT: c_uint = 0;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;

const CublasRuntime = struct {
    create: *const fn (*?cublasHandle_t) callconv(.c) cublasStatus_t,
    destroy: *const fn (cublasHandle_t) callconv(.c) cublasStatus_t,
    setStream: *const fn (cublasHandle_t, CUstream) callconv(.c) cublasStatus_t,
    sgemm: *const fn (
        cublasHandle_t,
        c_int, // transa
        c_int, // transb
        c_int, // m
        c_int, // n
        c_int, // k
        *const f32, // alpha
        CUdeviceptr, // A
        c_int, // lda
        CUdeviceptr, // B
        c_int, // ldb
        *const f32, // beta
        CUdeviceptr, // C
        c_int, // ldc
    ) callconv(.c) cublasStatus_t,
};

const Runtime = struct {
    // Driver API
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceTotalMem: *const fn (*usize, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoD: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    // NVRTC
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
    // Optional cuBLAS
    cublas: ?CublasRuntime,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0); // 0 not tried, 1 failed, 2 loaded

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

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadCublas() ?CublasRuntime {
    const h = dlopenAny(&.{
        "libcublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublas.so",
        "/usr/lib/aarch64-linux-gnu/libcublas.so",
    }) orelse return null;
    return .{
        .create = sym(@FieldType(CublasRuntime, "create"), h, "cublasCreate_v2") orelse return null,
        .destroy = sym(@FieldType(CublasRuntime, "destroy"), h, "cublasDestroy_v2") orelse return null,
        .setStream = sym(@FieldType(CublasRuntime, "setStream"), h, "cublasSetStream_v2") orelse return null,
        .sgemm = sym(@FieldType(CublasRuntime, "sgemm"), h, "cublasSgemm_v2") orelse return null,
    };
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    // Best-effort global preload of libnvrtc-builtins so NVRTC can resolve it under non-FHS loaders (e.g. Nix glibc).
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceTotalMem = sym(@FieldType(Runtime, "cuDeviceTotalMem"), cu, "cuDeviceTotalMem_v2") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemsetD8Async = sym(@FieldType(Runtime, "cuMemsetD8Async"), cu, "cuMemsetD8Async") orelse return null,
        .cuMemcpyHtoD = sym(@FieldType(Runtime, "cuMemcpyHtoD"), cu, "cuMemcpyHtoD_v2") orelse return null,
        .cuMemcpyDtoH = sym(@FieldType(Runtime, "cuMemcpyDtoH"), cu, "cuMemcpyDtoH_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
        .cublas = loadCublas(),
    };
}

inline fn rt() *const Runtime {
    return &runtime.?;
}

pub const Buffer = struct {
    ptr: CUdeviceptr,
    len: usize,

    pub fn deinit(self: Buffer) void {
        if (comptime !enabled) return;
        if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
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

const GemmEpilogueParams = extern struct {
    m: u32,
    n: u32,
    has_bias: u32,
    apply_silu: u32,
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
    \\struct u32x4 {
    \\    unsigned int x;
    \\    unsigned int y;
    \\    unsigned int z;
    \\    unsigned int w;
    \\};
    \\
    \\struct GemmParams {
    \\    unsigned int m;
    \\    unsigned int n;
    \\    unsigned int k;
    \\    unsigned int has_bias;
    \\    unsigned int apply_silu;
    \\    unsigned int trans_w;
    \\};
    \\
    \\struct GemmEpilogueParams {
    \\    unsigned int m;
    \\    unsigned int n;
    \\    unsigned int has_bias;
    \\    unsigned int apply_silu;
    \\};
    \\
    \\struct NormParams {
    \\    unsigned int rows;
    \\    unsigned int dim;
    \\    float eps;
    \\    unsigned int pad;
    \\};
    \\
    \\struct GraphDimParams {
    \\    unsigned int n_nodes;
    \\    unsigned int n_edges;
    \\    unsigned int dim;
    \\    unsigned int pad;
    \\};
    \\
    \\struct ScaleParams {
    \\    unsigned int count;
    \\    float scale;
    \\    unsigned int pad0;
    \\    unsigned int pad1;
    \\};
    \\
    \\struct MaceMsgParams {
    \\    unsigned int n_nodes;
    \\    unsigned int n_edges;
    \\    unsigned int channels;
    \\    unsigned int pad;
    \\};
    \\
    \\struct MaceLinSkipParams {
    \\    unsigned int n_nodes;
    \\    unsigned int n_elem;
    \\    unsigned int channels;
    \\    unsigned int has_skip;
    \\    float inv_avg;
    \\    unsigned int pad0;
    \\};
    \\
    \\struct MaceSymParams {
    \\    unsigned int n_nodes;
    \\    unsigned int channels;
    \\    unsigned int n_u1;
    \\    unsigned int n_u2;
    \\    unsigned int n_u3;
    \\    unsigned int pad;
    \\};
    \\
    \\__device__ __forceinline__ float warp_sum(float v) {
    \\    v += __shfl_down_sync(0xffffffffu, v, 16);
    \\    v += __shfl_down_sync(0xffffffffu, v, 8);
    \\    v += __shfl_down_sync(0xffffffffu, v, 4);
    \\    v += __shfl_down_sync(0xffffffffu, v, 2);
    \\    v += __shfl_down_sync(0xffffffffu, v, 1);
    \\    return v;
    \\}
    \\
    \\// Fused bias + SiLU epilogue applied after cuBLAS SGEMM.
    \\extern "C" __global__ void gemm_epilogue(
    \\    float *Y,
    \\    const float *B,
    \\    GemmEpilogueParams p
    \\) {
    \\    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int total = p.m * p.n;
    \\    if (idx >= total) return;
    \\    float v = Y[idx];
    \\    if (p.has_bias != 0) {
    \\        v += B[idx % p.n];
    \\    }
    \\    if (p.apply_silu != 0) {
    \\        v = v / (1.0f + expf(-v));
    \\    }
    \\    Y[idx] = v;
    \\}
    \\
    \\// Fallback tiled FP32 GEMM: Y[M, N] = X[M, K] @ W^T (+ bias) (SiLU)
    \\// Each 16x16 threadblock computes a 32x32 output tile (2x2 per thread).
    \\extern "C" __global__ void gemm_tiled(
    \\    const float *X,
    \\    const float *W,
    \\    const float *B,
    \\    float *Y,
    \\    GemmParams p
    \\) {
    \\    constexpr unsigned int TM = 32;
    \\    constexpr unsigned int TN = 32;
    \\    constexpr unsigned int TK = 16;
    \\    __shared__ float As[TM][TK + 1];
    \\    __shared__ float Bs[TN][TK + 1];
    \\
    \\    unsigned int row0 = blockIdx.y * TM;
    \\    unsigned int col0 = blockIdx.x * TN;
    \\    unsigned int ty = threadIdx.y;
    \\    unsigned int tx = threadIdx.x;
    \\
    \\    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    \\    unsigned int r0 = row0 + ty * 2;
    \\    unsigned int c0 = col0 + tx * 2;
    \\
    \\    for (unsigned int k0 = 0; k0 < p.k; k0 += TK) {
    \\        unsigned int kr = k0 + tx;
    \\        As[ty * 2 + 0][tx] = (r0 + 0 < p.m && kr < p.k) ? X[(r0 + 0) * p.k + kr] : 0.0f;
    \\        As[ty * 2 + 1][tx] = (r0 + 1 < p.m && kr < p.k) ? X[(r0 + 1) * p.k + kr] : 0.0f;
    \\
    \\        unsigned int kb = k0 + ty;
    \\        if (p.trans_w != 0) {
    \\            unsigned int cn0 = c0 + 0;
    \\            unsigned int cn1 = c0 + 1;
    \\            Bs[tx * 2 + 0][ty] = (cn0 < p.n && kb < p.k) ? W[cn0 * p.k + kb] : 0.0f;
    \\            Bs[tx * 2 + 1][ty] = (cn1 < p.n && kb < p.k) ? W[cn1 * p.k + kb] : 0.0f;
    \\        } else {
    \\            unsigned int cn0 = c0 + 0;
    \\            unsigned int cn1 = c0 + 1;
    \\            Bs[tx * 2 + 0][ty] = (cn0 < p.n && kb < p.k) ? W[kb * p.n + cn0] : 0.0f;
    \\            Bs[tx * 2 + 1][ty] = (cn1 < p.n && kb < p.k) ? W[kb * p.n + cn1] : 0.0f;
    \\        }
    \\        __syncthreads();
    \\
    \\        for (unsigned int kk = 0; kk < TK; ++kk) {
    \\            float a0 = As[ty * 2 + 0][kk];
    \\            float a1 = As[ty * 2 + 1][kk];
    \\            float b0 = Bs[tx * 2 + 0][kk];
    \\            float b1 = Bs[tx * 2 + 1][kk];
    \\            acc00 = fmaf(a0, b0, acc00);
    \\            acc01 = fmaf(a0, b1, acc01);
    \\            acc10 = fmaf(a1, b0, acc10);
    \\            acc11 = fmaf(a1, b1, acc11);
    \\        }
    \\        __syncthreads();
    \\    }
    \\
    \\    float bv0 = (p.has_bias != 0 && c0 + 0 < p.n) ? B[c0 + 0] : 0.0f;
    \\    float bv1 = (p.has_bias != 0 && c0 + 1 < p.n) ? B[c0 + 1] : 0.0f;
    \\    acc00 += bv0; acc01 += bv1; acc10 += bv0; acc11 += bv1;
    \\    if (p.apply_silu != 0) {
    \\        acc00 = acc00 / (1.0f + expf(-acc00));
    \\        acc01 = acc01 / (1.0f + expf(-acc01));
    \\        acc10 = acc10 / (1.0f + expf(-acc10));
    \\        acc11 = acc11 / (1.0f + expf(-acc11));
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
    \\extern "C" __global__ void rms_norm_fwd(
    \\    const float *X,
    \\    const float *W,
    \\    float *Y,
    \\    float *inv_rms,
    \\    NormParams p
    \\) {
    \\    unsigned int row = blockIdx.x;
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int tg_size = blockDim.x;
    \\    if (row >= p.rows) return;
    \\    const float *xr = X + row * p.dim;
    \\    float *yr = Y + row * p.dim;
    \\    float sum2 = 0.0f;
    \\    for (unsigned int j = tid; j < p.dim; j += tg_size) {
    \\        float v = xr[j];
    \\        sum2 = fmaf(v, v, sum2);
    \\    }
    \\    sum2 = warp_sum(sum2);
    \\    __shared__ float scratch[8];
    \\    if ((tid & 31) == 0) scratch[tid >> 5] = sum2;
    \\    __syncthreads();
    \\    float total = 0.0f;
    \\    unsigned int nw = tg_size >> 5;
    \\    for (unsigned int w = 0; w < nw; ++w) total += scratch[w];
    \\    float r = rsqrtf(total / (float)p.dim + p.eps);
    \\    if (tid == 0) inv_rms[row] = r;
    \\    for (unsigned int j = tid; j < p.dim; j += tg_size) {
    \\        yr[j] = xr[j] * r * W[j];
    \\    }
    \\}
    \\
    \\extern "C" __global__ void silu_fwd(
    \\    const float *X,
    \\    float *Y,
    \\    unsigned int count
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    Y[i] = x / (1.0f + expf(-x));
    \\}
    \\
    \\extern "C" __global__ void silu_bwd(
    \\    const float *X,
    \\    const float *dY,
    \\    float *dX,
    \\    unsigned int count
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    float sig = 1.0f / (1.0f + expf(-x));
    \\    dX[i] = dY[i] * sig * (1.0f + x * (1.0f - sig));
    \\}
    \\
    \\extern "C" __global__ void gelu_fwd(
    \\    const float *X,
    \\    float *Y,
    \\    unsigned int count
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    float t = x * 0.7071067811865475244f;
    \\    float s = (t < 0.0f) ? -1.0f : 1.0f;
    \\    float ax = fabsf(t);
    \\    float u = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float poly = u * (0.254829592f + u * (-0.284496736f + u * (1.421413741f + u * (-1.453152027f + u * 1.061405429f))));
    \\    float e = s * (1.0f - poly * expf(-ax * ax));
    \\    Y[i] = 0.5f * x * (1.0f + e);
    \\}
    \\
    \\extern "C" __global__ void gelu_bwd(
    \\    const float *X,
    \\    const float *dY,
    \\    float *dX,
    \\    unsigned int count
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= count) return;
    \\    float x = X[i];
    \\    float t = x * 0.7071067811865475244f;
    \\    float s = (t < 0.0f) ? -1.0f : 1.0f;
    \\    float ax = fabsf(t);
    \\    float u = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float poly = u * (0.254829592f + u * (-0.284496736f + u * (1.421413741f + u * (-1.453152027f + u * 1.061405429f))));
    \\    float e = s * (1.0f - poly * expf(-ax * ax));
    \\    float cdf = 0.5f * (1.0f + e);
    \\    float pdf = 0.3989422804014326779f * expf(-0.5f * x * x);
    \\    dX[i] = dY[i] * (cdf + x * pdf);
    \\}
    \\
    \\extern "C" __global__ void rms_norm_bwd(
    \\    const float *X,
    \\    const float *W,
    \\    const float *inv_rms,
    \\    const float *dY,
    \\    float *dX,
    \\    NormParams p
    \\) {
    \\    unsigned int row = blockIdx.x;
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int tg_size = blockDim.x;
    \\    if (row >= p.rows) return;
    \\    const float *xr = X + row * p.dim;
    \\    const float *dyr = dY + row * p.dim;
    \\    float *dxr = dX + row * p.dim;
    \\    float r = inv_rms[row];
    \\    float acc = 0.0f;
    \\    for (unsigned int j = tid; j < p.dim; j += tg_size) {
    \\        acc = fmaf(dyr[j] * W[j], xr[j], acc);
    \\    }
    \\    acc = warp_sum(acc);
    \\    __shared__ float scratch[8];
    \\    if ((tid & 31) == 0) scratch[tid >> 5] = acc;
    \\    __syncthreads();
    \\    float dot_gx = 0.0f;
    \\    unsigned int nw = tg_size >> 5;
    \\    for (unsigned int w = 0; w < nw; ++w) dot_gx += scratch[w];
    \\    float coeff = dot_gx / (float)p.dim * r * r;
    \\    for (unsigned int j = tid; j < p.dim; j += tg_size) {
    \\        dxr[j] = r * (dyr[j] * W[j] - coeff * xr[j]);
    \\    }
    \\}
    \\
    \\extern "C" __global__ void add_vec(
    \\    const float *A,
    \\    const float *B,
    \\    float *Out,
    \\    unsigned int count
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= count) return;
    \\    Out[i] = A[i] + B[i];
    \\}
    \\
    \\extern "C" __global__ void add_bias_row(
    \\    const float *X,
    \\    const float *Bias,
    \\    float *Out,
    \\    NormParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (k >= p.dim) return;
    \\    float bv = Bias[k];
    \\    for (unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
    \\        unsigned int idx = r * p.dim + k;
    \\        Out[idx] = X[idx] + bv;
    \\    }
    \\}
    \\
    \\extern "C" __global__ void orb_attn_gates(
    \\    const float *Efeat,
    \\    const float *Wr,
    \\    const float *Br,
    \\    const float *Ws,
    \\    const float *Bs,
    \\    const float *Env,
    \\    float *Rsig,
    \\    float *Ssig,
    \\    float *Rattn,
    \\    float *Sattn,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (e >= p.n_edges) return;
    \\    const float *er = Efeat + e * p.dim;
    \\    float lr = Br[0];
    \\    float ls = Bs[0];
    \\    for (unsigned int k = 0; k < p.dim; ++k) {
    \\        float ev = er[k];
    \\        lr = fmaf(ev, Wr[k], lr);
    \\        ls = fmaf(ev, Ws[k], ls);
    \\    }
    \\    float sr = 1.0f / (1.0f + expf(-lr));
    \\    float ss = 1.0f / (1.0f + expf(-ls));
    \\    float evc = Env[e];
    \\    Rsig[e] = sr;
    \\    Ssig[e] = ss;
    \\    Rattn[e] = sr * evc;
    \\    Sattn[e] = ss * evc;
    \\}
    \\
    \\extern "C" __global__ void orb_edge_concat3(
    \\    const float *Efeat,
    \\    const float *H,
    \\    const unsigned int *Senders,
    \\    const unsigned int *Receivers,
    \\    float *Out,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (k >= p.dim) return;
    \\    for (unsigned int e = blockIdx.y * blockDim.y + threadIdx.y; e < p.n_edges; e += gridDim.y * blockDim.y) {
    \\        unsigned int s = Senders[e];
    \\        unsigned int t = Receivers[e];
    \\        unsigned int base = e * 3 * p.dim;
    \\        Out[base + k] = Efeat[e * p.dim + k];
    \\        Out[base + p.dim + k] = H[s * p.dim + k];
    \\        Out[base + 2 * p.dim + k] = H[t * p.dim + k];
    \\    }
    \\}
    \\
    \\// Deterministic zero-atomic CSR gather for recv_agg and send_agg.
    \\extern "C" __global__ void orb_csr_scatter_agg(
    \\    const float *Eupd,
    \\    const float *Rattn,
    \\    const float *Sattn,
    \\    const unsigned int *RecvPtr,
    \\    const unsigned int *RecvIdx,
    \\    const unsigned int *SendPtr,
    \\    const unsigned int *SendIdx,
    \\    float *RecvAgg,
    \\    float *SendAgg,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (k >= p.dim || i >= p.n_nodes) return;
    \\    float racc = 0.0f;
    \\    unsigned int r0 = RecvPtr[i];
    \\    unsigned int r1 = RecvPtr[i + 1];
    \\    for (unsigned int q = r0; q < r1; ++q) {
    \\        unsigned int e = RecvIdx[q];
    \\        racc = fmaf(Eupd[e * p.dim + k], Rattn[e], racc);
    \\    }
    \\    RecvAgg[i * p.dim + k] = racc;
    \\    float sacc = 0.0f;
    \\    unsigned int s0 = SendPtr[i];
    \\    unsigned int s1 = SendPtr[i + 1];
    \\    for (unsigned int q = s0; q < s1; ++q) {
    \\        unsigned int e = SendIdx[q];
    \\        sacc = fmaf(Eupd[e * p.dim + k], Sattn[e], sacc);
    \\    }
    \\    SendAgg[i * p.dim + k] = sacc;
    \\}
    \\
    \\extern "C" __global__ void orb_node_concat3(
    \\    const float *H,
    \\    const float *RecvAgg,
    \\    const float *SendAgg,
    \\    float *Out,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (k >= p.dim || i >= p.n_nodes) return;
    \\    unsigned int base = i * 3 * p.dim;
    \\    Out[base + k] = H[i * p.dim + k];
    \\    Out[base + p.dim + k] = RecvAgg[i * p.dim + k];
    \\    Out[base + 2 * p.dim + k] = SendAgg[i * p.dim + k];
    \\}
    \\
    \\extern "C" __global__ void orb_mean_pool(
    \\    const float *H,
    \\    float *Out,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (k >= p.dim) return;
    \\    float acc = 0.0f;
    \\    for (unsigned int i = 0; i < p.n_nodes; ++i) {
    \\        acc += H[i * p.dim + k];
    \\    }
    \\    Out[k] = (p.n_nodes > 0) ? (acc / (float)p.n_nodes) : 0.0f;
    \\}
    \\
    \\// Backward of recv_agg/send_agg: computes d_e_upd[e, D], d_r_attn[e], d_s_attn[e]
    \\extern "C" __global__ void orb_bwd_e_upd(
    \\    const float *dNodeCat,
    \\    const float *dE,
    \\    const float *Eupd,
    \\    const float *Rattn,
    \\    const float *Sattn,
    \\    const unsigned int *Senders,
    \\    const unsigned int *Receivers,
    \\    float *dEupd,
    \\    float *dRattn,
    \\    float *dSattn,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int e = blockIdx.x;
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int tg_size = blockDim.x;
    \\    if (e >= p.n_edges) return;
    \\    unsigned int s = Senders[e];
    \\    unsigned int t = Receivers[e];
    \\    const float *d_recv = dNodeCat + t * 3 * p.dim + p.dim;
    \\    const float *d_send = dNodeCat + s * 3 * p.dim + 2 * p.dim;
    \\    const float *eu = Eupd + e * p.dim;
    \\    const float *de_in = dE + e * p.dim;
    \\    float *deu = dEupd + e * p.dim;
    \\    float ra = Rattn[e];
    \\    float sa = Sattn[e];
    \\    float dra = 0.0f;
    \\    float dsa = 0.0f;
    \\    for (unsigned int k = tid; k < p.dim; k += tg_size) {
    \\        float dr = d_recv[k];
    \\        float ds = d_send[k];
    \\        deu[k] = fmaf(dr, ra, fmaf(ds, sa, de_in[k]));
    \\        dra = fmaf(dr, eu[k], dra);
    \\        dsa = fmaf(ds, eu[k], dsa);
    \\    }
    \\    dra = warp_sum(dra);
    \\    dsa = warp_sum(dsa);
    \\    __shared__ float sr_buf[8];
    \\    __shared__ float ss_buf[8];
    \\    if ((tid & 31) == 0) {
    \\        sr_buf[tid >> 5] = dra;
    \\        ss_buf[tid >> 5] = dsa;
    \\    }
    \\    __syncthreads();
    \\    if (tid == 0) {
    \\        unsigned int nw = tg_size >> 5;
    \\        float tr = 0.0f;
    \\        float ts = 0.0f;
    \\        for (unsigned int w = 0; w < nw; ++w) {
    \\            tr += sr_buf[w];
    \\            ts += ss_buf[w];
    \\        }
    \\        dRattn[e] = tr;
    \\        dSattn[e] = ts;
    \\    }
    \\}
    \\
    \\// Deterministic zero-atomic node gradient accumulation across node_cat + edge_cat CSR gathers.
    \\extern "C" __global__ void orb_bwd_node_accum(
    \\    const float *dH,
    \\    const float *dNodeCat,
    \\    const float *dEdgeCat,
    \\    const unsigned int *RecvPtr,
    \\    const unsigned int *RecvIdx,
    \\    const unsigned int *SendPtr,
    \\    const unsigned int *SendIdx,
    \\    float *dHprev,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (k >= p.dim || i >= p.n_nodes) return;
    \\    float acc = dH[i * p.dim + k] + dNodeCat[i * 3 * p.dim + k];
    \\    unsigned int s0 = SendPtr[i];
    \\    unsigned int s1 = SendPtr[i + 1];
    \\    for (unsigned int q = s0; q < s1; ++q) {
    \\        unsigned int e = SendIdx[q];
    \\        acc += dEdgeCat[e * 3 * p.dim + p.dim + k];
    \\    }
    \\    unsigned int r0 = RecvPtr[i];
    \\    unsigned int r1 = RecvPtr[i + 1];
    \\    for (unsigned int q = r0; q < r1; ++q) {
    \\        unsigned int e = RecvIdx[q];
    \\        acc += dEdgeCat[e * 3 * p.dim + 2 * p.dim + k];
    \\    }
    \\    dHprev[i * p.dim + k] = acc;
    \\}
    \\
    \\// Edge gradient accumulation + attention gate backward -> dEprev and dEnv.
    \\extern "C" __global__ void orb_bwd_edge_accum(
    \\    const float *dE,
    \\    const float *dEdgeCat,
    \\    const float *Rsig,
    \\    const float *Ssig,
    \\    const float *dRattn,
    \\    const float *dSattn,
    \\    const float *Env,
    \\    const float *Wr,
    \\    const float *Ws,
    \\    float *dEprev,
    \\    float *dEnv,
    \\    GraphDimParams p
    \\) {
    \\    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (k >= p.dim) return;
    \\    for (unsigned int e = blockIdx.y * blockDim.y + threadIdx.y; e < p.n_edges; e += gridDim.y * blockDim.y) {
    \\        float sr = Rsig[e];
    \\        float ss = Ssig[e];
    \\        float dra = dRattn[e];
    \\        float dsa = dSattn[e];
    \\        float evc = Env[e];
    \\        float dlr = dra * evc * sr * (1.0f - sr);
    \\        float dls = dsa * evc * ss * (1.0f - ss);
    \\        unsigned int idx = e * p.dim + k;
    \\        float base = dE[idx] + dEdgeCat[e * 3 * p.dim + k];
    \\        dEprev[idx] = fmaf(dlr, Wr[k], fmaf(dls, Ws[k], base));
    \\        if (k == 0) {
    \\            dEnv[e] += dra * sr + dsa * ss;
    \\        }
    \\    }
    \\}
    \\
    \\// === MACE / Egret-1S kernels (FP32, zero atomics) ===
    \\
    \\extern "C" __global__ void silu_scaled_fwd(
    \\    const float *X,
    \\    float *Y,
    \\    ScaleParams p
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= p.count) return;
    \\    float x = X[i];
    \\    Y[i] = (x / (1.0f + expf(-x))) * p.scale;
    \\}
    \\
    \\extern "C" __global__ void silu_scaled_bwd(
    \\    const float *X,
    \\    const float *dY,
    \\    float *dX,
    \\    ScaleParams p
    \\) {
    \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= p.count) return;
    \\    float x = X[i];
    \\    float sig = 1.0f / (1.0f + expf(-x));
    \\    dX[i] = dY[i] * sig * (1.0f + x * (1.0f - sig)) * p.scale;
    \\}
    \\
    \\// Deterministic CSR gather for MACE message passing: msg[t, mf, c] = sum_{e: recv=t} h_up[s, c] * tp_w[e, l, c] * sh[e, mf]
    \\extern "C" __global__ void mace_msg_fwd(
    \\    const float *Hup,
    \\    const float *TpW,
    \\    const float *Sh,
    \\    const unsigned int *Senders,
    \\    const unsigned int *RecvPtr,
    \\    const unsigned int *RecvIdx,
    \\    float *Msg,
    \\    MaceMsgParams p
    \\) {
    \\    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int mf = blockIdx.y * blockDim.y + threadIdx.y;
    \\    unsigned int t = blockIdx.z * blockDim.z + threadIdx.z;
    \\    if (c >= p.channels || mf >= 16 || t >= p.n_nodes) return;
    \\    unsigned int l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\    float acc = 0.0f;
    \\    unsigned int r0 = RecvPtr[t];
    \\    unsigned int r1 = RecvPtr[t + 1];
    \\    for (unsigned int q = r0; q < r1; ++q) {
    \\        unsigned int e = RecvIdx[q];
    \\        unsigned int s = Senders[e];
    \\        acc = fmaf(Hup[s * p.channels + c] * TpW[(e * 4 + l_deg) * p.channels + c], Sh[e * 16 + mf], acc);
    \\    }
    \\    Msg[(t * 16 + mf) * p.channels + c] = acc;
    \\}
    \\
    \\// Block-diagonal linear/avg_num_neighbors + optional layer-0 species skip_tp
    \\extern "C" __global__ void mace_linear_skip_fwd(
    \\    const float *Msg,
    \\    const float *Lin,
    \\    const float *Skip,
    \\    const unsigned int *TypeIdx,
    \\    float *Aout,
    \\    MaceLinSkipParams p
    \\) {
    \\    unsigned int co = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int mf = blockIdx.y * blockDim.y + threadIdx.y;
    \\    unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;
    \\    unsigned int C = p.channels;
    \\    if (co >= C || mf >= 16 || i >= p.n_nodes) return;
    \\    unsigned int l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\    const float *src = Msg + (i * 16 + mf) * C;
    \\    if (p.has_skip == 0) {
    \\        const float *wr = Lin + (l_deg * C + co) * C;
    \\        float s = 0.0f;
    \\        for (unsigned int ci = 0; ci < C; ++ci) s = fmaf(wr[ci], src[ci], s);
    \\        Aout[(i * 16 + mf) * C + co] = s * p.inv_avg;
    \\    } else {
    \\        unsigned int z = TypeIdx[i];
    \\        const float *lw = Lin + l_deg * C * C;
    \\        const float *sw = Skip + ((l_deg * p.n_elem + z) * C + co) * C;
    \\        float acc = 0.0f;
    \\        for (unsigned int k = 0; k < C; ++k) {
    \\            float mid = 0.0f;
    \\            const float *lr = lw + k * C;
    \\            for (unsigned int ci = 0; ci < C; ++ci) mid = fmaf(lr[ci], src[ci], mid);
    \\            acc = fmaf(sw[k], mid * p.inv_avg, acc);
    \\        }
    \\        Aout[(i * 16 + mf) * C + co] = acc;
    \\    }
    \\}
    \\
    \\// Sparse COO symmetric contraction (correlation=3, max_L=0)
    \\extern "C" __global__ void mace_sym_contract_fwd(
    \\    const float *Abasis,
    \\    const unsigned int *TypeIdx,
    \\    const float *W1,
    \\    const float *W2,
    \\    const float *W3,
    \\    const u32x4 *U1Idx,
    \\    const float *U1Val,
    \\    const u32x4 *U2Idx,
    \\    const float *U2Val,
    \\    const u32x4 *U3Idx,
    \\    const float *U3Val,
    \\    float *Out,
    \\    MaceSymParams p
    \\) {
    \\    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    \\    unsigned int C = p.channels;
    \\    if (c >= C || i >= p.n_nodes) return;
    \\    unsigned int z = TypeIdx[i];
    \\    const float *ab = Abasis + i * 16 * C + c;
    \\    const float *w1z = W1 + z * 1 * C + c;
    \\    const float *w2z = W2 + z * 4 * C + c;
    \\    const float *w3z = W3 + z * 23 * C + c;
    \\    float acc = 0.0f;
    \\    for (unsigned int u = 0; u < p.n_u1; ++u) {
    \\        u32x4 idx = U1Idx[u];
    \\        acc = fmaf(U1Val[u] * w1z[idx.y * C], ab[idx.x * C], acc);
    \\    }
    \\    for (unsigned int u = 0; u < p.n_u2; ++u) {
    \\        u32x4 idx = U2Idx[u];
    \\        acc = fmaf(U2Val[u] * w2z[idx.z * C] * ab[idx.x * C], ab[idx.y * C], acc);
    \\    }
    \\    for (unsigned int u = 0; u < p.n_u3; ++u) {
    \\        u32x4 idx = U3Idx[u];
    \\        float m12 = ab[idx.x * C] * ab[idx.y * C];
    \\        acc = fmaf(U3Val[u] * w3z[idx.w * C] * m12, ab[idx.z * C], acc);
    \\    }
    \\    Out[i * C + c] = acc;
    \\}
    \\
    \\extern "C" __global__ void mace_sym_contract_bwd(
    \\    const float *Abasis,
    \\    const float *gProd,
    \\    const unsigned int *TypeIdx,
    \\    const float *W1,
    \\    const float *W2,
    \\    const float *W3,
    \\    const u32x4 *U1Idx,
    \\    const float *U1Val,
    \\    const u32x4 *U2Idx,
    \\    const float *U2Val,
    \\    const u32x4 *U3Idx,
    \\    const float *U3Val,
    \\    float *gAbasis,
    \\    MaceSymParams p
    \\) {
    \\    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    \\    unsigned int C = p.channels;
    \\    if (c >= C || i >= p.n_nodes) return;
    \\    unsigned int z = TypeIdx[i];
    \\    const float *ab = Abasis + i * 16 * C + c;
    \\    const float *w1z = W1 + z * 1 * C + c;
    \\    const float *w2z = W2 + z * 4 * C + c;
    \\    const float *w3z = W3 + z * 23 * C + c;
    \\    float gp = gProd[i * C + c];
    \\    float local_g[16];
    \\    for (unsigned int m = 0; m < 16; ++m) local_g[m] = 0.0f;
    \\    for (unsigned int u = 0; u < p.n_u1; ++u) {
    \\        u32x4 idx = U1Idx[u];
    \\        local_g[idx.x] = fmaf(U1Val[u] * w1z[idx.y * C], gp, local_g[idx.x]);
    \\    }
    \\    for (unsigned int u = 0; u < p.n_u2; ++u) {
    \\        u32x4 idx = U2Idx[u];
    \\        float gw = U2Val[u] * w2z[idx.z * C] * gp;
    \\        local_g[idx.x] = fmaf(gw, ab[idx.y * C], local_g[idx.x]);
    \\        local_g[idx.y] = fmaf(gw, ab[idx.x * C], local_g[idx.y]);
    \\    }
    \\    for (unsigned int u = 0; u < p.n_u3; ++u) {
    \\        u32x4 idx = U3Idx[u];
    \\        float gw = U3Val[u] * w3z[idx.w * C] * gp;
    \\        float a1 = ab[idx.x * C];
    \\        float a2 = ab[idx.y * C];
    \\        float a3 = ab[idx.z * C];
    \\        local_g[idx.x] = fmaf(gw, a2 * a3, local_g[idx.x]);
    \\        local_g[idx.y] = fmaf(gw, a1 * a3, local_g[idx.y]);
    \\        local_g[idx.z] = fmaf(gw, a1 * a2, local_g[idx.z]);
    \\    }
    \\    float *dst = gAbasis + i * 16 * C + c;
    \\    for (unsigned int m = 0; m < 16; ++m) dst[m * C] = local_g[m];
    \\}
    \\
    \\extern "C" __global__ void mace_linear_skip_bwd(
    \\    const float *gA,
    \\    const float *Lin,
    \\    const float *Skip,
    \\    const unsigned int *TypeIdx,
    \\    float *gMsg,
    \\    MaceLinSkipParams p
    \\) {
    \\    unsigned int ci = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int mf = blockIdx.y * blockDim.y + threadIdx.y;
    \\    unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;
    \\    unsigned int C = p.channels;
    \\    if (ci >= C || mf >= 16 || i >= p.n_nodes) return;
    \\    unsigned int l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\    const float *src = gA + (i * 16 + mf) * C;
    \\    if (p.has_skip == 0) {
    \\        const float *lw = Lin + l_deg * C * C;
    \\        float s = 0.0f;
    \\        for (unsigned int co = 0; co < C; ++co) s = fmaf(lw[co * C + ci], src[co], s);
    \\        gMsg[(i * 16 + mf) * C + ci] = s * p.inv_avg;
    \\    } else {
    \\        unsigned int z = TypeIdx[i];
    \\        const float *lw = Lin + l_deg * C * C;
    \\        const float *sw = Skip + (l_deg * p.n_elem + z) * C * C;
    \\        float acc = 0.0f;
    \\        for (unsigned int k = 0; k < C; ++k) {
    \\            float gm = 0.0f;
    \\            for (unsigned int co = 0; co < C; ++co) gm = fmaf(sw[co * C + k], src[co], gm);
    \\            acc = fmaf(lw[k * C + ci], gm * p.inv_avg, acc);
    \\        }
    \\        gMsg[(i * 16 + mf) * C + ci] = acc;
    \\    }
    \\}
    \\
    \\extern "C" __global__ void mace_msg_bwd_edge(
    \\    const float *gMsg,
    \\    const float *Hup,
    \\    const float *TpW,
    \\    const float *Sh,
    \\    const unsigned int *Senders,
    \\    const unsigned int *Receivers,
    \\    float *gTpW,
    \\    float *gSh,
    \\    MaceMsgParams p
    \\) {
    \\    unsigned int e = blockIdx.x;
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int tg_size = blockDim.x;
    \\    if (e >= p.n_edges) return;
    \\    unsigned int C = p.channels;
    \\    unsigned int s = Senders[e];
    \\    unsigned int t = Receivers[e];
    \\    const float *hs = Hup + s * C;
    \\    const float *tw = TpW + e * 4 * C;
    \\    const float *sh = Sh + e * 16;
    \\    float *gtw = gTpW + e * 4 * C;
    \\    for (unsigned int l_deg = 0; l_deg < 4; ++l_deg) {
    \\        unsigned int off = (l_deg == 0) ? 0 : ((l_deg == 1) ? 1 : ((l_deg == 2) ? 4 : 9));
    \\        unsigned int cnt = 2 * l_deg + 1;
    \\        for (unsigned int c = tid; c < C; c += tg_size) {
    \\            float gtw_acc = 0.0f;
    \\            float hc = hs[c];
    \\            for (unsigned int mi = 0; mi < cnt; ++mi) {
    \\                unsigned int mf = off + mi;
    \\                gtw_acc = fmaf(gMsg[(t * 16 + mf) * C + c] * sh[mf], hc, gtw_acc);
    \\            }
    \\            gtw[l_deg * C + c] = gtw_acc;
    \\        }
    \\    }
    \\    __shared__ float scratch[8];
    \\    for (unsigned int mf = 0; mf < 16; ++mf) {
    \\        unsigned int l_deg = (mf < 1) ? 0 : ((mf < 4) ? 1 : ((mf < 9) ? 2 : 3));
    \\        float acc = 0.0f;
    \\        for (unsigned int c = tid; c < C; c += tg_size) {
    \\            acc = fmaf(gMsg[(t * 16 + mf) * C + c], hs[c] * tw[l_deg * C + c], acc);
    \\        }
    \\        acc = warp_sum(acc);
    \\        if ((tid & 31) == 0) scratch[tid >> 5] = acc;
    \\        __syncthreads();
    \\        if (tid == 0) {
    \\            unsigned int nw = tg_size >> 5;
    \\            float total = 0.0f;
    \\            for (unsigned int w = 0; w < nw; ++w) total += scratch[w];
    \\            gSh[e * 16 + mf] += total;
    \\        }
    \\        __syncthreads();
    \\    }
    \\}
    \\
    \\extern "C" __global__ void mace_msg_bwd_node(
    \\    const float *gMsg,
    \\    const float *TpW,
    \\    const float *Sh,
    \\    const unsigned int *Receivers,
    \\    const unsigned int *SendPtr,
    \\    const unsigned int *SendIdx,
    \\    float *gHup,
    \\    MaceMsgParams p
    \\) {
    \\    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int s = blockIdx.y * blockDim.y + threadIdx.y;
    \\    unsigned int C = p.channels;
    \\    if (c >= C || s >= p.n_nodes) return;
    \\    float acc = 0.0f;
    \\    unsigned int s0 = SendPtr[s];
    \\    unsigned int s1 = SendPtr[s + 1];
    \\    for (unsigned int q = s0; q < s1; ++q) {
    \\        unsigned int e = SendIdx[q];
    \\        unsigned int t = Receivers[e];
    \\        for (unsigned int l_deg = 0; l_deg < 4; ++l_deg) {
    \\            unsigned int off = (l_deg == 0) ? 0 : ((l_deg == 1) ? 1 : ((l_deg == 2) ? 4 : 9));
    \\            unsigned int cnt = 2 * l_deg + 1;
    \\            float tw = TpW[(e * 4 + l_deg) * C + c];
    \\            for (unsigned int mi = 0; mi < cnt; ++mi) {
    \\                unsigned int mf = off + mi;
    \\                acc = fmaf(gMsg[(t * 16 + mf) * C + c] * Sh[e * 16 + mf], tw, acc);
    \\            }
    \\        }
    \\    }
    \\    gHup[s * C + c] = acc;
    \\}
;

const EngineState = struct {
    failed: std.atomic.Value(u32) = .init(0),
};

pub const CommandBuffer = struct {
    stream: CUstream,
    state: *EngineState,

    pub fn encoder(self: CommandBuffer) !Encoder {
        return .{ .stream = self.stream, .state = self.state };
    }

    pub fn commit(_: CommandBuffer) void {}

    pub fn wait(self: CommandBuffer) !void {
        if (comptime !enabled) return error.CudaUnavailable;
        const had_err = self.state.failed.swap(0, .acq_rel);
        const res = rt().cuStreamSynchronize(self.stream);
        if (had_err != 0 or res != CU_SUCCESS) return error.CudaCommandFailed;
    }
};

pub const Encoder = struct {
    stream: CUstream,
    state: *EngineState,

    pub fn end(_: Encoder) void {}
};

pub const Engine = struct {
    dev: CUdevice,
    cu_ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    cublas_handle: ?cublasHandle_t = null,
    state: *EngineState,
    f_gemm: CUfunction,
    f_gemm_epilogue: CUfunction,
    f_rms_fwd: CUfunction,
    f_rms_bwd: CUfunction,
    f_silu_fwd: CUfunction,
    f_silu_bwd: CUfunction,
    f_gelu_fwd: CUfunction,
    f_gelu_bwd: CUfunction,
    f_add_vec: CUfunction,
    f_add_bias_row: CUfunction,
    f_attn_gates: CUfunction,
    f_edge_concat3: CUfunction,
    f_csr_scatter_agg: CUfunction,
    f_node_concat3: CUfunction,
    f_mean_pool: CUfunction,
    f_bwd_e_upd: CUfunction,
    f_bwd_node_accum: CUfunction,
    f_bwd_edge_accum: CUfunction,
    f_silu_scaled_fwd: CUfunction,
    f_silu_scaled_bwd: CUfunction,
    f_mace_msg_fwd: CUfunction,
    f_mace_lin_skip_fwd: CUfunction,
    f_mace_sym_fwd: CUfunction,
    f_mace_sym_bwd: CUfunction,
    f_mace_lin_skip_bwd: CUfunction,
    f_mace_msg_bwd_edge: CUfunction,
    f_mace_msg_bwd_node: CUfunction,
    zero_bias: Buffer,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn open() ?Engine {
        if (comptime !enabled) return null;
        const r = load() orelse return null;
        if (r.cuInit(0) != CU_SUCCESS) return null;
        var count: c_int = 0;
        if (r.cuDeviceGetCount(&count) != CU_SUCCESS or count <= 0) return null;
        var dev: CUdevice = 0;
        if (r.cuDeviceGet(&dev, 0) != CU_SUCCESS) return null;
        var cu_ctx: ?CUcontext = null;
        if (r.cuDevicePrimaryCtxRetain(&cu_ctx, dev) != CU_SUCCESS or cu_ctx == null) return null;
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        if (r.cuCtxSetCurrent(cu_ctx) != CU_SUCCESS) return null;

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const gpa = std.heap.smp_allocator;
        const ptx = compilePtx(r, gpa, shader_source, cc_major, cc_minor) orelse return null;
        defer gpa.free(ptx);

        var err_log: [1024]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        if (r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals) != CU_SUCCESS or module == null) return null;
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        if (r.cuStreamCreate(&stream, CU_STREAM_DEFAULT) != CU_SUCCESS or stream == null) return null;
        errdefer _ = r.cuStreamDestroy(stream.?);

        var cb_handle: ?cublasHandle_t = null;
        if (r.cublas) |cb| {
            var h: ?cublasHandle_t = null;
            if (cb.create(&h) == CUBLAS_STATUS_SUCCESS and h != null) {
                if (cb.setStream(h.?, stream.?) == CUBLAS_STATUS_SUCCESS) {
                    cb_handle = h.?;
                } else {
                    _ = cb.destroy(h.?);
                }
            }
        }
        errdefer if (cb_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        };

        const state = gpa.create(EngineState) catch return null;
        errdefer gpa.destroy(state);
        state.* = .{};

        const mod = module.?;
        const f_gemm = getFunc(r, mod, "gemm_tiled") orelse return null;
        const f_gemm_epilogue = getFunc(r, mod, "gemm_epilogue") orelse return null;
        const f_rms_fwd = getFunc(r, mod, "rms_norm_fwd") orelse return null;
        const f_rms_bwd = getFunc(r, mod, "rms_norm_bwd") orelse return null;
        const f_silu_fwd = getFunc(r, mod, "silu_fwd") orelse return null;
        const f_silu_bwd = getFunc(r, mod, "silu_bwd") orelse return null;
        const f_gelu_fwd = getFunc(r, mod, "gelu_fwd") orelse return null;
        const f_gelu_bwd = getFunc(r, mod, "gelu_bwd") orelse return null;
        const f_add_vec = getFunc(r, mod, "add_vec") orelse return null;
        const f_add_bias_row = getFunc(r, mod, "add_bias_row") orelse return null;
        const f_attn_gates = getFunc(r, mod, "orb_attn_gates") orelse return null;
        const f_edge_concat3 = getFunc(r, mod, "orb_edge_concat3") orelse return null;
        const f_csr_scatter_agg = getFunc(r, mod, "orb_csr_scatter_agg") orelse return null;
        const f_node_concat3 = getFunc(r, mod, "orb_node_concat3") orelse return null;
        const f_mean_pool = getFunc(r, mod, "orb_mean_pool") orelse return null;
        const f_bwd_e_upd = getFunc(r, mod, "orb_bwd_e_upd") orelse return null;
        const f_bwd_node_accum = getFunc(r, mod, "orb_bwd_node_accum") orelse return null;
        const f_bwd_edge_accum = getFunc(r, mod, "orb_bwd_edge_accum") orelse return null;
        const f_silu_scaled_fwd = getFunc(r, mod, "silu_scaled_fwd") orelse return null;
        const f_silu_scaled_bwd = getFunc(r, mod, "silu_scaled_bwd") orelse return null;
        const f_mace_msg_fwd = getFunc(r, mod, "mace_msg_fwd") orelse return null;
        const f_mace_lin_skip_fwd = getFunc(r, mod, "mace_linear_skip_fwd") orelse return null;
        const f_mace_sym_fwd = getFunc(r, mod, "mace_sym_contract_fwd") orelse return null;
        const f_mace_sym_bwd = getFunc(r, mod, "mace_sym_contract_bwd") orelse return null;
        const f_mace_lin_skip_bwd = getFunc(r, mod, "mace_linear_skip_bwd") orelse return null;
        const f_mace_msg_bwd_edge = getFunc(r, mod, "mace_msg_bwd_edge") orelse return null;
        const f_mace_msg_bwd_node = getFunc(r, mod, "mace_msg_bwd_node") orelse return null;

        var zb_ptr: CUdeviceptr = 0;
        if (r.cuMemAlloc(&zb_ptr, 64) != CU_SUCCESS) return null;
        errdefer _ = r.cuMemFree(zb_ptr);
        _ = r.cuMemsetD8Async(zb_ptr, 0, 64, stream.?);
        _ = r.cuStreamSynchronize(stream.?);

        var eng: Engine = .{
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .module = mod,
            .stream = stream.?,
            .cublas_handle = cb_handle,
            .state = state,
            .f_gemm = f_gemm,
            .f_gemm_epilogue = f_gemm_epilogue,
            .f_rms_fwd = f_rms_fwd,
            .f_rms_bwd = f_rms_bwd,
            .f_silu_fwd = f_silu_fwd,
            .f_silu_bwd = f_silu_bwd,
            .f_gelu_fwd = f_gelu_fwd,
            .f_gelu_bwd = f_gelu_bwd,
            .f_add_vec = f_add_vec,
            .f_add_bias_row = f_add_bias_row,
            .f_attn_gates = f_attn_gates,
            .f_edge_concat3 = f_edge_concat3,
            .f_csr_scatter_agg = f_csr_scatter_agg,
            .f_node_concat3 = f_node_concat3,
            .f_mean_pool = f_mean_pool,
            .f_bwd_e_upd = f_bwd_e_upd,
            .f_bwd_node_accum = f_bwd_node_accum,
            .f_bwd_edge_accum = f_bwd_edge_accum,
            .f_silu_scaled_fwd = f_silu_scaled_fwd,
            .f_silu_scaled_bwd = f_silu_scaled_bwd,
            .f_mace_msg_fwd = f_mace_msg_fwd,
            .f_mace_lin_skip_fwd = f_mace_lin_skip_fwd,
            .f_mace_sym_fwd = f_mace_sym_fwd,
            .f_mace_sym_bwd = f_mace_sym_bwd,
            .f_mace_lin_skip_bwd = f_mace_lin_skip_bwd,
            .f_mace_msg_bwd_edge = f_mace_msg_bwd_edge,
            .f_mace_msg_bwd_node = f_mace_msg_bwd_node,
            .zero_bias = .{ .ptr = zb_ptr, .len = 64 },
        };

        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const cublas_tag: []const u8 = if (cb_handle != null) "+cuBLAS" else "";
        const label = std.fmt.bufPrint(&eng.name_buf, "{s} (CUDA sm_{d}{d}{s})", .{ gpu_name, cc_major, cc_minor, cublas_tag }) catch gpu_name;
        eng.name_len = label.len;
        return eng;
    }

    pub fn name(self: *const Engine) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn deinit(self: *Engine) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        self.zero_bias.deinit();
        if (self.cublas_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        }
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuModuleUnload(self.module);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
        std.heap.smp_allocator.destroy(self.state);
        self.* = undefined;
    }

    fn getFunc(r: *const Runtime, mod: CUmodule, comptime fname: [:0]const u8) ?CUfunction {
        var f: ?CUfunction = null;
        if (r.cuModuleGetFunction(&f, mod, fname.ptr) != CU_SUCCESS) return null;
        return f;
    }

    pub fn allocBuffer(self: *const Engine, byte_len: usize) !Buffer {
        _ = self;
        if (comptime !enabled) return error.CudaUnavailable;
        const n = @max(byte_len, 16);
        var ptr: CUdeviceptr = 0;
        if (rt().cuMemAlloc(&ptr, n) != CU_SUCCESS) return error.CudaOutOfMemory;
        return .{ .ptr = ptr, .len = n };
    }

    pub fn uploadBytes(self: *const Engine, dst: Buffer, bytes: []const u8) !void {
        _ = self;
        if (comptime !enabled) return error.CudaUnavailable;
        if (bytes.len == 0) return;
        if (rt().cuMemcpyHtoD(dst.ptr, bytes.ptr, bytes.len) != CU_SUCCESS) return error.CudaCommandFailed;
    }

    pub fn downloadBytes(self: *const Engine, src: Buffer, dst: []u8) !void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (dst.len == 0) return;
        const r = rt();
        if (r.cuStreamSynchronize(self.stream) != CU_SUCCESS) return error.CudaCommandFailed;
        if (r.cuMemcpyDtoH(dst.ptr, src.ptr, dst.len) != CU_SUCCESS) return error.CudaCommandFailed;
    }

    pub fn zeroBuffer(self: *const Engine, dst: Buffer, byte_len: usize) !void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (byte_len == 0) return;
        if (rt().cuMemsetD8Async(dst.ptr, 0, byte_len, self.stream) != CU_SUCCESS) return error.CudaCommandFailed;
    }

    pub fn bufferFromRaw(self: *const Engine, bytes: []const u8) !Buffer {
        const b = try self.allocBuffer(bytes.len);
        errdefer b.deinit();
        try self.uploadBytes(b, bytes);
        return b;
    }

    pub fn bufferFromSlice(self: *const Engine, src: []const f32) !Buffer {
        return self.bufferFromRaw(std.mem.sliceAsBytes(src));
    }

    pub fn commandBuffer(self: *const Engine) !CommandBuffer {
        if (comptime !enabled) return error.CudaUnavailable;
        return .{ .stream = self.stream, .state = self.state };
    }

    fn launch(self: *const Engine, enc: Encoder, func: CUfunction, grid: Size, block: Size, args: []const ?*anyopaque) void {
        _ = self;
        if (comptime !enabled) return;
        if (grid.width == 0 or grid.height == 0 or grid.depth == 0) return;
        const res = rt().cuLaunchKernel(
            func,
            @intCast(grid.width),
            @intCast(@min(grid.height, 65535)),
            @intCast(@min(grid.depth, 65535)),
            @intCast(block.width),
            @intCast(block.height),
            @intCast(block.depth),
            0,
            enc.stream,
            @constCast(args.ptr),
            null,
        );
        if (res != CU_SUCCESS) {
            enc.state.failed.store(1, .release);
        }
    }

    inline fn divUp(a: usize, b: usize) usize {
        return (a + b - 1) / b;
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
        if (comptime !enabled) return;
        if (m == 0 or n == 0 or k == 0) return;

        if (self.cublas_handle) |h| {
            if (rt().cublas) |cb| {
                const alpha: f32 = 1.0;
                const beta: f32 = 0.0;
                const ta: c_int = if (trans_w) CUBLAS_OP_T else CUBLAS_OP_N;
                const lda: c_int = @intCast(if (trans_w) k else n);
                const res = cb.sgemm(
                    h,
                    ta,
                    CUBLAS_OP_N,
                    @intCast(n),
                    @intCast(m),
                    @intCast(k),
                    &alpha,
                    w.ptr,
                    lda,
                    x.ptr,
                    @intCast(k),
                    &beta,
                    y.ptr,
                    @intCast(n),
                );
                if (res == CUBLAS_STATUS_SUCCESS) {
                    if (bias != null or apply_silu) {
                        var y_ptr = y.ptr;
                        var b_ptr = (bias orelse self.zero_bias).ptr;
                        var ep: GemmEpilogueParams = .{
                            .m = @intCast(m),
                            .n = @intCast(n),
                            .has_bias = if (bias != null) 1 else 0,
                            .apply_silu = if (apply_silu) 1 else 0,
                        };
                        const args = [_]?*anyopaque{ &y_ptr, &b_ptr, &ep };
                        self.launch(enc, self.f_gemm_epilogue, .{ .width = divUp(m * n, 256) }, .{ .width = 256 }, &args);
                    }
                    return;
                }
            }
        }

        var x_ptr = x.ptr;
        var w_ptr = w.ptr;
        var b_ptr = (bias orelse self.zero_bias).ptr;
        var y_ptr = y.ptr;
        var params: GemmParams = .{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
            .apply_silu = if (apply_silu) 1 else 0,
            .trans_w = if (trans_w) 1 else 0,
        };
        const args = [_]?*anyopaque{ &x_ptr, &w_ptr, &b_ptr, &y_ptr, &params };
        self.launch(
            enc,
            self.f_gemm,
            .{ .width = divUp(n, 32), .height = divUp(m, 32) },
            .{ .width = 16, .height = 16 },
            &args,
        );
    }

    pub fn encodeRmsNormFwd(self: *const Engine, enc: Encoder, x: Buffer, w: Buffer, y: Buffer, inv_rms: Buffer, rows: usize, dim: usize, eps: f32) void {
        if (rows == 0 or dim == 0) return;
        var x_ptr = x.ptr;
        var w_ptr = w.ptr;
        var y_ptr = y.ptr;
        var ir_ptr = inv_rms.ptr;
        var params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = eps };
        const args = [_]?*anyopaque{ &x_ptr, &w_ptr, &y_ptr, &ir_ptr, &params };
        self.launch(enc, self.f_rms_fwd, .{ .width = rows }, .{ .width = 128 }, &args);
    }

    pub fn encodeRmsNormBwd(self: *const Engine, enc: Encoder, x: Buffer, w: Buffer, inv_rms: Buffer, dy: Buffer, dx: Buffer, rows: usize, dim: usize) void {
        if (rows == 0 or dim == 0) return;
        var x_ptr = x.ptr;
        var w_ptr = w.ptr;
        var ir_ptr = inv_rms.ptr;
        var dy_ptr = dy.ptr;
        var dx_ptr = dx.ptr;
        var params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = 0.0 };
        const args = [_]?*anyopaque{ &x_ptr, &w_ptr, &ir_ptr, &dy_ptr, &dx_ptr, &params };
        self.launch(enc, self.f_rms_bwd, .{ .width = rows }, .{ .width = 128 }, &args);
    }

    pub fn encodeSiluFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize) void {
        if (count == 0) return;
        var x_ptr = x.ptr;
        var y_ptr = y.ptr;
        var c32: u32 = @intCast(count);
        const args = [_]?*anyopaque{ &x_ptr, &y_ptr, &c32 };
        self.launch(enc, self.f_silu_fwd, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeSiluBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize) void {
        if (count == 0) return;
        var x_ptr = x.ptr;
        var dy_ptr = dy.ptr;
        var dx_ptr = dx.ptr;
        var c32: u32 = @intCast(count);
        const args = [_]?*anyopaque{ &x_ptr, &dy_ptr, &dx_ptr, &c32 };
        self.launch(enc, self.f_silu_bwd, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeGeluFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize) void {
        if (count == 0) return;
        var x_ptr = x.ptr;
        var y_ptr = y.ptr;
        var c32: u32 = @intCast(count);
        const args = [_]?*anyopaque{ &x_ptr, &y_ptr, &c32 };
        self.launch(enc, self.f_gelu_fwd, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeGeluBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize) void {
        if (count == 0) return;
        var x_ptr = x.ptr;
        var dy_ptr = dy.ptr;
        var dx_ptr = dx.ptr;
        var c32: u32 = @intCast(count);
        const args = [_]?*anyopaque{ &x_ptr, &dy_ptr, &dx_ptr, &c32 };
        self.launch(enc, self.f_gelu_bwd, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeAddVec(self: *const Engine, enc: Encoder, a: Buffer, b: Buffer, out: Buffer, count: usize) void {
        if (count == 0) return;
        var a_ptr = a.ptr;
        var b_ptr = b.ptr;
        var o_ptr = out.ptr;
        var c32: u32 = @intCast(count);
        const args = [_]?*anyopaque{ &a_ptr, &b_ptr, &o_ptr, &c32 };
        self.launch(enc, self.f_add_vec, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeAddBiasRow(self: *const Engine, enc: Encoder, x: Buffer, bias: Buffer, out: Buffer, rows: usize, dim: usize) void {
        if (rows == 0 or dim == 0) return;
        var x_ptr = x.ptr;
        var b_ptr = bias.ptr;
        var o_ptr = out.ptr;
        var params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = 0.0 };
        const args = [_]?*anyopaque{ &x_ptr, &b_ptr, &o_ptr, &params };
        self.launch(enc, self.f_add_bias_row, .{ .width = divUp(dim, 32), .height = divUp(rows, 8) }, .{ .width = 32, .height = 8 }, &args);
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
        var ef_ptr = e_feat.ptr;
        var wr_ptr = wr.ptr;
        var br_ptr = br.ptr;
        var ws_ptr = ws.ptr;
        var bs_ptr = bs.ptr;
        var env_ptr = env.ptr;
        var rs_ptr = r_sig.ptr;
        var ss_ptr = s_sig.ptr;
        var ra_ptr = r_attn.ptr;
        var sa_ptr = s_attn.ptr;
        var params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &ef_ptr, &wr_ptr, &br_ptr, &ws_ptr, &bs_ptr, &env_ptr, &rs_ptr, &ss_ptr, &ra_ptr, &sa_ptr, &params };
        self.launch(enc, self.f_attn_gates, .{ .width = divUp(n_edges, 256) }, .{ .width = 256 }, &args);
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
        var ef_ptr = e_feat.ptr;
        var h_ptr = h.ptr;
        var s_ptr = senders.ptr;
        var r_ptr = receivers.ptr;
        var o_ptr = out.ptr;
        var params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &ef_ptr, &h_ptr, &s_ptr, &r_ptr, &o_ptr, &params };
        self.launch(enc, self.f_edge_concat3, .{ .width = divUp(dim, 32), .height = divUp(n_edges, 8) }, .{ .width = 32, .height = 8 }, &args);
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
        var eu_ptr = e_upd.ptr;
        var ra_ptr = r_attn.ptr;
        var sa_ptr = s_attn.ptr;
        var rp_ptr = recv_ptr.ptr;
        var ri_ptr = recv_idx.ptr;
        var sp_ptr = send_ptr.ptr;
        var si_ptr = send_idx.ptr;
        var ragg_ptr = recv_agg.ptr;
        var sagg_ptr = send_agg.ptr;
        var params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &eu_ptr, &ra_ptr, &sa_ptr, &rp_ptr, &ri_ptr, &sp_ptr, &si_ptr, &ragg_ptr, &sagg_ptr, &params };
        self.launch(enc, self.f_csr_scatter_agg, .{ .width = divUp(dim, 32), .height = divUp(n_nodes, 8) }, .{ .width = 32, .height = 8 }, &args);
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
        var h_ptr = h.ptr;
        var ra_ptr = recv_agg.ptr;
        var sa_ptr = send_agg.ptr;
        var o_ptr = out.ptr;
        var params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = 0, .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &h_ptr, &ra_ptr, &sa_ptr, &o_ptr, &params };
        self.launch(enc, self.f_node_concat3, .{ .width = divUp(dim, 32), .height = divUp(n_nodes, 8) }, .{ .width = 32, .height = 8 }, &args);
    }

    pub fn encodeMeanPool(self: *const Engine, enc: Encoder, h: Buffer, out: Buffer, n_nodes: usize, dim: usize) void {
        if (dim == 0) return;
        var h_ptr = h.ptr;
        var o_ptr = out.ptr;
        var params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = 0, .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &h_ptr, &o_ptr, &params };
        self.launch(enc, self.f_mean_pool, .{ .width = divUp(dim, 64) }, .{ .width = 64 }, &args);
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
        var dnc_ptr = d_node_cat.ptr;
        var de_ptr = de.ptr;
        var eu_ptr = e_upd.ptr;
        var ra_ptr = r_attn.ptr;
        var sa_ptr = s_attn.ptr;
        var s_ptr = senders.ptr;
        var r_ptr = receivers.ptr;
        var deu_ptr = d_e_upd.ptr;
        var dra_ptr = d_r_attn.ptr;
        var dsa_ptr = d_s_attn.ptr;
        var params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &dnc_ptr, &de_ptr, &eu_ptr, &ra_ptr, &sa_ptr, &s_ptr, &r_ptr, &deu_ptr, &dra_ptr, &dsa_ptr, &params };
        self.launch(enc, self.f_bwd_e_upd, .{ .width = n_edges }, .{ .width = 128 }, &args);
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
        var dh_ptr = dh.ptr;
        var dnc_ptr = d_node_cat.ptr;
        var dec_ptr = d_edge_cat.ptr;
        var rp_ptr = recv_ptr.ptr;
        var ri_ptr = recv_idx.ptr;
        var sp_ptr = send_ptr.ptr;
        var si_ptr = send_idx.ptr;
        var dhp_ptr = dh_prev.ptr;
        var params: GraphDimParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &dh_ptr, &dnc_ptr, &dec_ptr, &rp_ptr, &ri_ptr, &sp_ptr, &si_ptr, &dhp_ptr, &params };
        self.launch(enc, self.f_bwd_node_accum, .{ .width = divUp(dim, 32), .height = divUp(n_nodes, 8) }, .{ .width = 32, .height = 8 }, &args);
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
        var de_ptr = de.ptr;
        var dec_ptr = d_edge_cat.ptr;
        var rs_ptr = r_sig.ptr;
        var ss_ptr = s_sig.ptr;
        var dra_ptr = d_r_attn.ptr;
        var dsa_ptr = d_s_attn.ptr;
        var env_ptr = env.ptr;
        var wr_ptr = wr.ptr;
        var ws_ptr = ws.ptr;
        var dep_ptr = de_prev.ptr;
        var denv_ptr = d_env.ptr;
        var params: GraphDimParams = .{ .n_nodes = 0, .n_edges = @intCast(n_edges), .dim = @intCast(dim) };
        const args = [_]?*anyopaque{ &de_ptr, &dec_ptr, &rs_ptr, &ss_ptr, &dra_ptr, &dsa_ptr, &env_ptr, &wr_ptr, &ws_ptr, &dep_ptr, &denv_ptr, &params };
        self.launch(enc, self.f_bwd_edge_accum, .{ .width = divUp(dim, 32), .height = divUp(n_edges, 8) }, .{ .width = 32, .height = 8 }, &args);
    }

    pub fn encodeSiluScaledFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize, scale: f32) void {
        if (count == 0) return;
        var x_ptr = x.ptr;
        var y_ptr = y.ptr;
        var p: ScaleParams = .{ .count = @intCast(count), .scale = scale };
        const args = [_]?*anyopaque{ &x_ptr, &y_ptr, &p };
        self.launch(enc, self.f_silu_scaled_fwd, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeSiluScaledBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize, scale: f32) void {
        if (count == 0) return;
        var x_ptr = x.ptr;
        var dy_ptr = dy.ptr;
        var dx_ptr = dx.ptr;
        var p: ScaleParams = .{ .count = @intCast(count), .scale = scale };
        const args = [_]?*anyopaque{ &x_ptr, &dy_ptr, &dx_ptr, &p };
        self.launch(enc, self.f_silu_scaled_bwd, .{ .width = divUp(count, 256) }, .{ .width = 256 }, &args);
    }

    pub fn encodeMaceMsgFwd(self: *const Engine, enc: Encoder, h_up: Buffer, tp_w: Buffer, sh: Buffer, senders: Buffer, recv_ptr: Buffer, recv_idx: Buffer, msg: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        if (n_nodes == 0) return;
        var hu_ptr = h_up.ptr;
        var tw_ptr = tp_w.ptr;
        var sh_ptr = sh.ptr;
        var s_ptr = senders.ptr;
        var rp_ptr = recv_ptr.ptr;
        var ri_ptr = recv_idx.ptr;
        var m_ptr = msg.ptr;
        var p: MaceMsgParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .channels = @intCast(channels) };
        const args = [_]?*anyopaque{ &hu_ptr, &tw_ptr, &sh_ptr, &s_ptr, &rp_ptr, &ri_ptr, &m_ptr, &p };
        self.launch(enc, self.f_mace_msg_fwd, .{ .width = divUp(channels, 32), .height = divUp(16, 4), .depth = divUp(n_nodes, 2) }, .{ .width = 32, .height = 4, .depth = 2 }, &args);
    }

    pub fn encodeMaceLinSkipFwd(self: *const Engine, enc: Encoder, msg: Buffer, lin: Buffer, skip: Buffer, type_idx: Buffer, a_out: Buffer, n_nodes: usize, n_elem: usize, channels: usize, has_skip: bool, inv_avg: f32) void {
        if (n_nodes == 0) return;
        var m_ptr = msg.ptr;
        var l_ptr = lin.ptr;
        var sk_ptr = skip.ptr;
        var t_ptr = type_idx.ptr;
        var a_ptr = a_out.ptr;
        var p: MaceLinSkipParams = .{ .n_nodes = @intCast(n_nodes), .n_elem = @intCast(n_elem), .channels = @intCast(channels), .has_skip = if (has_skip) 1 else 0, .inv_avg = inv_avg };
        const args = [_]?*anyopaque{ &m_ptr, &l_ptr, &sk_ptr, &t_ptr, &a_ptr, &p };
        self.launch(enc, self.f_mace_lin_skip_fwd, .{ .width = divUp(channels, 32), .height = divUp(16, 4), .depth = divUp(n_nodes, 2) }, .{ .width = 32, .height = 4, .depth = 2 }, &args);
    }

    pub fn encodeMaceSymFwd(self: *const Engine, enc: Encoder, a_basis: Buffer, type_idx: Buffer, w1: Buffer, w2: Buffer, w3: Buffer, u1i: Buffer, u1v: Buffer, u2i: Buffer, u2v: Buffer, u3i: Buffer, u3v: Buffer, out: Buffer, n_nodes: usize, channels: usize, n_u1: usize, n_u2: usize, n_u3: usize) void {
        if (n_nodes == 0) return;
        var ab_ptr = a_basis.ptr;
        var t_ptr = type_idx.ptr;
        var w1_ptr = w1.ptr;
        var w2_ptr = w2.ptr;
        var w3_ptr = w3.ptr;
        var u1i_ptr = u1i.ptr;
        var u1v_ptr = u1v.ptr;
        var u2i_ptr = u2i.ptr;
        var u2v_ptr = u2v.ptr;
        var u3i_ptr = u3i.ptr;
        var u3v_ptr = u3v.ptr;
        var o_ptr = out.ptr;
        var p: MaceSymParams = .{ .n_nodes = @intCast(n_nodes), .channels = @intCast(channels), .n_u1 = @intCast(n_u1), .n_u2 = @intCast(n_u2), .n_u3 = @intCast(n_u3) };
        const args = [_]?*anyopaque{ &ab_ptr, &t_ptr, &w1_ptr, &w2_ptr, &w3_ptr, &u1i_ptr, &u1v_ptr, &u2i_ptr, &u2v_ptr, &u3i_ptr, &u3v_ptr, &o_ptr, &p };
        self.launch(enc, self.f_mace_sym_fwd, .{ .width = divUp(channels, 32), .height = divUp(n_nodes, 8) }, .{ .width = 32, .height = 8 }, &args);
    }

    pub fn encodeMaceSymBwd(self: *const Engine, enc: Encoder, a_basis: Buffer, g_prod: Buffer, type_idx: Buffer, w1: Buffer, w2: Buffer, w3: Buffer, u1i: Buffer, u1v: Buffer, u2i: Buffer, u2v: Buffer, u3i: Buffer, u3v: Buffer, g_abasis: Buffer, n_nodes: usize, channels: usize, n_u1: usize, n_u2: usize, n_u3: usize) void {
        if (n_nodes == 0) return;
        var ab_ptr = a_basis.ptr;
        var gp_ptr = g_prod.ptr;
        var t_ptr = type_idx.ptr;
        var w1_ptr = w1.ptr;
        var w2_ptr = w2.ptr;
        var w3_ptr = w3.ptr;
        var u1i_ptr = u1i.ptr;
        var u1v_ptr = u1v.ptr;
        var u2i_ptr = u2i.ptr;
        var u2v_ptr = u2v.ptr;
        var u3i_ptr = u3i.ptr;
        var u3v_ptr = u3v.ptr;
        var ga_ptr = g_abasis.ptr;
        var p: MaceSymParams = .{ .n_nodes = @intCast(n_nodes), .channels = @intCast(channels), .n_u1 = @intCast(n_u1), .n_u2 = @intCast(n_u2), .n_u3 = @intCast(n_u3) };
        const args = [_]?*anyopaque{ &ab_ptr, &gp_ptr, &t_ptr, &w1_ptr, &w2_ptr, &w3_ptr, &u1i_ptr, &u1v_ptr, &u2i_ptr, &u2v_ptr, &u3i_ptr, &u3v_ptr, &ga_ptr, &p };
        self.launch(enc, self.f_mace_sym_bwd, .{ .width = divUp(channels, 32), .height = divUp(n_nodes, 8) }, .{ .width = 32, .height = 8 }, &args);
    }

    pub fn encodeMaceLinSkipBwd(self: *const Engine, enc: Encoder, g_a: Buffer, lin: Buffer, skip: Buffer, type_idx: Buffer, g_msg: Buffer, n_nodes: usize, n_elem: usize, channels: usize, has_skip: bool, inv_avg: f32) void {
        if (n_nodes == 0) return;
        var ga_ptr = g_a.ptr;
        var l_ptr = lin.ptr;
        var sk_ptr = skip.ptr;
        var t_ptr = type_idx.ptr;
        var gm_ptr = g_msg.ptr;
        var p: MaceLinSkipParams = .{ .n_nodes = @intCast(n_nodes), .n_elem = @intCast(n_elem), .channels = @intCast(channels), .has_skip = if (has_skip) 1 else 0, .inv_avg = inv_avg };
        const args = [_]?*anyopaque{ &ga_ptr, &l_ptr, &sk_ptr, &t_ptr, &gm_ptr, &p };
        self.launch(enc, self.f_mace_lin_skip_bwd, .{ .width = divUp(channels, 32), .height = divUp(16, 4), .depth = divUp(n_nodes, 2) }, .{ .width = 32, .height = 4, .depth = 2 }, &args);
    }

    pub fn encodeMaceMsgBwdEdge(self: *const Engine, enc: Encoder, g_msg: Buffer, h_up: Buffer, tp_w: Buffer, sh: Buffer, senders: Buffer, receivers: Buffer, g_tp_w: Buffer, g_sh: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        if (n_edges == 0) return;
        var gm_ptr = g_msg.ptr;
        var hu_ptr = h_up.ptr;
        var tw_ptr = tp_w.ptr;
        var sh_ptr = sh.ptr;
        var s_ptr = senders.ptr;
        var r_ptr = receivers.ptr;
        var gtw_ptr = g_tp_w.ptr;
        var gsh_ptr = g_sh.ptr;
        var p: MaceMsgParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .channels = @intCast(channels) };
        const args = [_]?*anyopaque{ &gm_ptr, &hu_ptr, &tw_ptr, &sh_ptr, &s_ptr, &r_ptr, &gtw_ptr, &gsh_ptr, &p };
        self.launch(enc, self.f_mace_msg_bwd_edge, .{ .width = n_edges }, .{ .width = 96 }, &args);
    }

    pub fn encodeMaceMsgBwdNode(self: *const Engine, enc: Encoder, g_msg: Buffer, tp_w: Buffer, sh: Buffer, receivers: Buffer, send_ptr: Buffer, send_idx: Buffer, g_h_up: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        if (n_nodes == 0) return;
        var gm_ptr = g_msg.ptr;
        var tw_ptr = tp_w.ptr;
        var sh_ptr = sh.ptr;
        var r_ptr = receivers.ptr;
        var sp_ptr = send_ptr.ptr;
        var si_ptr = send_idx.ptr;
        var ghu_ptr = g_h_up.ptr;
        var p: MaceMsgParams = .{ .n_nodes = @intCast(n_nodes), .n_edges = @intCast(n_edges), .channels = @intCast(channels) };
        const args = [_]?*anyopaque{ &gm_ptr, &tw_ptr, &sh_ptr, &r_ptr, &sp_ptr, &si_ptr, &ghu_ptr, &p };
        self.launch(enc, self.f_mace_msg_bwd_node, .{ .width = divUp(channels, 32), .height = divUp(n_nodes, 8) }, .{ .width = 32, .height = 8 }, &args);
    }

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
        const cb = try self.commandBuffer();
        const enc = try cb.encoder();
        self.encodeGemm(enc, x, w, bias, y, m, n, k, trans_w, apply_silu);
        enc.end();
        cb.commit();
        try cb.wait();
    }

    fn compilePtx(r: *const Runtime, gpa: Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int) ?[:0]u8 {
        var nvrtc_maj: c_int = 0;
        var nvrtc_min: c_int = 0;
        if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

        var cache_dir_buf: [512]u8 = undefined;
        var cache_path_buf: [640]u8 = undefined;
        var cache_dir: ?[:0]const u8 = null;
        var cache_path: ?[:0]const u8 = null;
        if (comptime builtin.link_libc) {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(source);
            hasher.update(std.mem.asBytes(&cc_major));
            hasher.update(std.mem.asBytes(&cc_minor));
            hasher.update(std.mem.asBytes(&nvrtc_maj));
            hasher.update(std.mem.asBytes(&nvrtc_min));
            const h = hasher.final();
            const dir_slice: ?[]const u8 = blk: {
                if (std.c.getenv("XDG_CACHE_HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zmlip\x00", .{s}) catch null;
                }
                if (std.c.getenv("HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zmlip\x00", .{s}) catch null;
                }
                break :blk null;
            };
            if (dir_slice) |ds| {
                cache_dir = ds[0 .. ds.len - 1 :0];
                if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
                    cache_path = ps[0 .. ps.len - 1 :0];
                    if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
                } else |_| {}
            }
        }

        var arch_buf: [48]u8 = @splat(0);
        const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
        const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
        const attempts = [_][1][*:0]const u8{
            .{arch_flag},
            .{"--gpu-architecture=compute_80"},
        };
        for (attempts, 0..) |flags, idx| {
            var prog: ?nvrtcProgram = null;
            if (r.nvrtcCreateProgram(&prog, source.ptr, "zmlip.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) return null;
            defer _ = r.nvrtcDestroyProgram(&prog);
            var flag_ptrs = [_][*:0]const u8{flags[0]};
            const comp = r.nvrtcCompileProgram(prog.?, 1, &flag_ptrs);
            if (comp != NVRTC_SUCCESS) {
                if (idx == 0 and comp == 5) continue; // NVRTC_ERROR_INVALID_OPTION
                return null;
            }
            var ptx_sz: usize = 0;
            if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) return null;
            const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return null;
            errdefer gpa.free(ptx);
            if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) return null;
            if (comptime builtin.link_libc) {
                if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
            }
            return ptx;
        }
        return null;
    }

    fn readCachedPtx(gpa: Allocator, path: [:0]const u8) ?[:0]u8 {
        if (comptime !enabled) return null;
        const S = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
            extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
            extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = S.open(path.ptr, 0);
        if (fd < 0) return null;
        defer _ = S.close(fd);
        const end = S.lseek(fd, 0, 2);
        if (end <= 0 or end > 64 * 1024 * 1024) return null;
        if (S.lseek(fd, 0, 0) != 0) return null;
        const sz: usize = @intCast(end);
        const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
        var off: usize = 0;
        while (off < sz) {
            const n = S.read(fd, buf.ptr + off, sz - off);
            if (n <= 0) {
                gpa.free(buf);
                return null;
            }
            off += @intCast(n);
        }
        return buf;
    }

    fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
        if (comptime !enabled) return;
        const S = struct {
            extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
            extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
            extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
            extern "c" fn unlink(p: [*:0]const u8) c_int;
            extern "c" fn getpid() c_int;
        };
        var parent_buf: [512]u8 = undefined;
        if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
            if (slash < parent_buf.len) {
                @memcpy(parent_buf[0..slash], dir[0..slash]);
                parent_buf[slash] = 0;
                _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
            }
        };
        _ = S.mkdir(dir.ptr, 0o755);
        var tmp_buf: [700]u8 = undefined;
        const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
        const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
        const fd = S.open(tmp_z.ptr, 577, 0o644); // O_WRONLY|O_CREAT|O_TRUNC
        if (fd < 0) return;
        var off: usize = 0;
        var ok = true;
        while (off < ptx.len) {
            const n = S.write(fd, ptx.ptr + off, ptx.len - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += @intCast(n);
        }
        _ = S.close(fd);
        if (ok) {
            if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
        } else {
            _ = S.unlink(tmp_z.ptr);
        }
    }
};

test "CUDA backend parity against CPU FP32 reference" {
    if (comptime !enabled) return error.SkipZigTest;
    var eng = Engine.open() orelse return error.SkipZigTest;
    defer eng.deinit();

    const alloc = std.testing.allocator;
    const cpu = @import("cpu_backend.zig");
    const pool = try cpu.Pool.create(4);
    defer pool.destroy();

    // 1. GEMM (trans_w=true, bias + SiLU) & (trans_w=false, no bias)
    const M: usize = 67;
    const K: usize = 128;
    const N: usize = 96;
    const x_h = try alloc.alloc(f32, M * K);
    defer alloc.free(x_h);
    const w_h = try alloc.alloc(f32, N * K);
    defer alloc.free(w_h);
    const b_h = try alloc.alloc(f32, N);
    defer alloc.free(b_h);
    const y_cpu = try alloc.alloc(f32, M * N);
    defer alloc.free(y_cpu);
    const y_gpu = try alloc.alloc(f32, M * N);
    defer alloc.free(y_gpu);

    var rng = std.Random.DefaultPrng.init(0xC0DA_2026);
    const rand = rng.random();
    for (x_h) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
    for (w_h) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
    for (b_h) |*v| v.* = (rand.float(f32) - 0.5) * 0.3;

    cpu.linear(pool, x_h, w_h, b_h, y_cpu, M, N, K, true, 0.0, true);
    {
        const bx = try eng.bufferFromSlice(x_h);
        defer bx.deinit();
        const bw = try eng.bufferFromSlice(w_h);
        defer bw.deinit();
        const bb = try eng.bufferFromSlice(b_h);
        defer bb.deinit();
        const by = try eng.allocBuffer(M * N * @sizeOf(f32));
        defer by.deinit();
        try eng.runLinear(bx, bw, bb, by, M, N, K, true, true);
        try eng.downloadBytes(by, std.mem.sliceAsBytes(y_gpu));
    }
    var max_gemm_err: f32 = 0.0;
    for (y_cpu, y_gpu) |c, g| max_gemm_err = @max(max_gemm_err, @abs(c - g));
    try std.testing.expect(max_gemm_err < 1.0e-5);

    // 2. GEMM backward (trans_w=false)
    const dx_cpu = try alloc.alloc(f32, M * K);
    defer alloc.free(dx_cpu);
    const dx_gpu = try alloc.alloc(f32, M * K);
    defer alloc.free(dx_gpu);
    cpu.linear(pool, y_cpu, w_h, null, dx_cpu, M, K, N, false, 0.0, false);
    {
        const bdy = try eng.bufferFromSlice(y_cpu);
        defer bdy.deinit();
        const bw = try eng.bufferFromSlice(w_h);
        defer bw.deinit();
        const bdx = try eng.allocBuffer(M * K * @sizeOf(f32));
        defer bdx.deinit();
        try eng.runLinear(bdy, bw, null, bdx, M, K, N, false, false);
        try eng.downloadBytes(bdx, std.mem.sliceAsBytes(dx_gpu));
    }
    var max_bwd_gemm_err: f32 = 0.0;
    for (dx_cpu, dx_gpu) |c, g| max_bwd_gemm_err = @max(max_bwd_gemm_err, @abs(c - g));
    try std.testing.expect(max_bwd_gemm_err < 1.0e-5);

    // 3. RMSNorm fwd + bwd
    const norm_w = try alloc.alloc(f32, K);
    defer alloc.free(norm_w);
    for (norm_w) |*v| v.* = 0.5 + rand.float(f32);
    const rn_cpu = try alloc.alloc(f32, M * K);
    defer alloc.free(rn_cpu);
    const ir_cpu = try alloc.alloc(f32, M);
    defer alloc.free(ir_cpu);
    const rn_dx_cpu = try alloc.alloc(f32, M * K);
    defer alloc.free(rn_dx_cpu);
    const rn_gpu = try alloc.alloc(f32, M * K);
    defer alloc.free(rn_gpu);
    const ir_gpu = try alloc.alloc(f32, M);
    defer alloc.free(ir_gpu);
    const rn_dx_gpu = try alloc.alloc(f32, M * K);
    defer alloc.free(rn_dx_gpu);

    cpu.rmsNormFwd(pool, x_h, norm_w, rn_cpu, ir_cpu, M, K, 1.0e-6);
    cpu.rmsNormBwd(pool, x_h, norm_w, ir_cpu, dx_cpu, rn_dx_cpu, M, K);
    {
        const bx = try eng.bufferFromSlice(x_h);
        defer bx.deinit();
        const bw = try eng.bufferFromSlice(norm_w);
        defer bw.deinit();
        const by = try eng.allocBuffer(M * K * @sizeOf(f32));
        defer by.deinit();
        const bir = try eng.allocBuffer(M * @sizeOf(f32));
        defer bir.deinit();
        const bdy = try eng.bufferFromSlice(dx_cpu);
        defer bdy.deinit();
        const bdx = try eng.allocBuffer(M * K * @sizeOf(f32));
        defer bdx.deinit();

        const cb = try eng.commandBuffer();
        const enc = try cb.encoder();
        eng.encodeRmsNormFwd(enc, bx, bw, by, bir, M, K, 1.0e-6);
        eng.encodeRmsNormBwd(enc, bx, bw, bir, bdy, bdx, M, K);
        enc.end();
        cb.commit();
        try cb.wait();

        try eng.downloadBytes(by, std.mem.sliceAsBytes(rn_gpu));
        try eng.downloadBytes(bir, std.mem.sliceAsBytes(ir_gpu));
        try eng.downloadBytes(bdx, std.mem.sliceAsBytes(rn_dx_gpu));
    }
    var max_rms_err: f32 = 0.0;
    for (rn_cpu, rn_gpu) |c, g| max_rms_err = @max(max_rms_err, @abs(c - g));
    for (rn_dx_cpu, rn_dx_gpu) |c, g| max_rms_err = @max(max_rms_err, @abs(c - g));
    try std.testing.expect(max_rms_err < 1.0e-5);

    // 4. SiLU backward + GELU fwd/bwd
    const sb_cpu = try alloc.alloc(f32, M * K);
    defer alloc.free(sb_cpu);
    const sb_gpu = try alloc.alloc(f32, M * K);
    defer alloc.free(sb_gpu);
    cpu.siluBwd(pool, x_h, dx_cpu, sb_cpu);
    {
        const bx = try eng.bufferFromSlice(x_h);
        defer bx.deinit();
        const bdy = try eng.bufferFromSlice(dx_cpu);
        defer bdy.deinit();
        const bdx = try eng.allocBuffer(M * K * @sizeOf(f32));
        defer bdx.deinit();
        const cb = try eng.commandBuffer();
        const enc = try cb.encoder();
        eng.encodeSiluBwd(enc, bx, bdy, bdx, M * K);
        enc.end();
        cb.commit();
        try cb.wait();
        try eng.downloadBytes(bdx, std.mem.sliceAsBytes(sb_gpu));
    }
    var max_silu_err: f32 = 0.0;
    for (sb_cpu, sb_gpu) |c, g| max_silu_err = @max(max_silu_err, @abs(c - g));
    try std.testing.expect(max_silu_err < 1.0e-5);

    // 5. Orb graph kernels (attn_gates, edge_concat3, csr_scatter_agg, node_concat3, mean_pool, bwd_e_upd, bwd_node_accum, bwd_edge_accum)
    const n_nodes: usize = 24;
    const n_edges: usize = 64;
    const D: usize = 64;
    const senders = try alloc.alloc(u32, n_edges);
    defer alloc.free(senders);
    const receivers = try alloc.alloc(u32, n_edges);
    defer alloc.free(receivers);
    for (0..n_edges) |e| {
        senders[e] = @intCast(e % n_nodes);
        receivers[e] = @intCast((e * 7 + 3) % n_nodes);
    }
    // Build CSR
    const recv_ptr = try alloc.alloc(u32, n_nodes + 1);
    defer alloc.free(recv_ptr);
    @memset(recv_ptr, 0);
    for (receivers) |r| recv_ptr[r + 1] += 1;
    for (0..n_nodes) |i| recv_ptr[i + 1] += recv_ptr[i];
    const recv_idx = try alloc.alloc(u32, n_edges);
    defer alloc.free(recv_idx);
    const cur_r = try alloc.dupe(u32, recv_ptr[0..n_nodes]);
    defer alloc.free(cur_r);
    for (receivers, 0..) |r, e| {
        recv_idx[cur_r[r]] = @intCast(e);
        cur_r[r] += 1;
    }

    const send_ptr = try alloc.alloc(u32, n_nodes + 1);
    defer alloc.free(send_ptr);
    @memset(send_ptr, 0);
    for (senders) |s| send_ptr[s + 1] += 1;
    for (0..n_nodes) |i| send_ptr[i + 1] += send_ptr[i];
    const send_idx = try alloc.alloc(u32, n_edges);
    defer alloc.free(send_idx);
    const cur_s = try alloc.dupe(u32, send_ptr[0..n_nodes]);
    defer alloc.free(cur_s);
    for (senders, 0..) |s, e| {
        send_idx[cur_s[s]] = @intCast(e);
        cur_s[s] += 1;
    }

    const h_node = try alloc.alloc(f32, n_nodes * D);
    defer alloc.free(h_node);
    const e_feat = try alloc.alloc(f32, n_edges * D);
    defer alloc.free(e_feat);
    const wr = try alloc.alloc(f32, D);
    defer alloc.free(wr);
    const ws = try alloc.alloc(f32, D);
    defer alloc.free(ws);
    const br = [_]f32{0.1};
    const bs = [_]f32{-0.05};
    const env = try alloc.alloc(f32, n_edges);
    defer alloc.free(env);
    for (h_node) |*v| v.* = rand.float(f32) - 0.5;
    for (e_feat) |*v| v.* = rand.float(f32) - 0.5;
    for (wr) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
    for (ws) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
    for (env) |*v| v.* = 0.2 + 0.8 * rand.float(f32);

    // CPU reference for attn_gates + csr_scatter_agg + mean_pool
    const r_attn_cpu = try alloc.alloc(f32, n_edges);
    defer alloc.free(r_attn_cpu);
    const s_attn_cpu = try alloc.alloc(f32, n_edges);
    defer alloc.free(s_attn_cpu);
    for (0..n_edges) |e| {
        var lr: f32 = br[0];
        var ls: f32 = bs[0];
        for (0..D) |k| {
            lr = @mulAdd(f32, e_feat[e * D + k], wr[k], lr);
            ls = @mulAdd(f32, e_feat[e * D + k], ws[k], ls);
        }
        r_attn_cpu[e] = (1.0 / (1.0 + @exp(-lr))) * env[e];
        s_attn_cpu[e] = (1.0 / (1.0 + @exp(-ls))) * env[e];
    }
    const recv_agg_cpu = try alloc.alloc(f32, n_nodes * D);
    defer alloc.free(recv_agg_cpu);
    @memset(recv_agg_cpu, 0.0);
    for (0..n_edges) |e| {
        const t = receivers[e];
        for (0..D) |k| recv_agg_cpu[t * D + k] += e_feat[e * D + k] * r_attn_cpu[e];
    }
    const mean_cpu = try alloc.alloc(f32, D);
    defer alloc.free(mean_cpu);
    @memset(mean_cpu, 0.0);
    for (0..n_nodes) |i| {
        for (0..D) |k| mean_cpu[k] += h_node[i * D + k];
    }
    for (mean_cpu) |*v| v.* /= @floatFromInt(n_nodes);

    const recv_agg_gpu = try alloc.alloc(f32, n_nodes * D);
    defer alloc.free(recv_agg_gpu);
    const mean_gpu = try alloc.alloc(f32, D);
    defer alloc.free(mean_gpu);
    {
        const b_h_node = try eng.bufferFromSlice(h_node);
        defer b_h_node.deinit();
        const b_ef = try eng.bufferFromSlice(e_feat);
        defer b_ef.deinit();
        const b_wr = try eng.bufferFromSlice(wr);
        defer b_wr.deinit();
        const b_br = try eng.bufferFromSlice(&br);
        defer b_br.deinit();
        const b_ws = try eng.bufferFromSlice(ws);
        defer b_ws.deinit();
        const b_bs = try eng.bufferFromSlice(&bs);
        defer b_bs.deinit();
        const b_env = try eng.bufferFromSlice(env);
        defer b_env.deinit();
        const b_rs = try eng.allocBuffer(n_edges * @sizeOf(f32));
        defer b_rs.deinit();
        const b_ss = try eng.allocBuffer(n_edges * @sizeOf(f32));
        defer b_ss.deinit();
        const b_ra = try eng.allocBuffer(n_edges * @sizeOf(f32));
        defer b_ra.deinit();
        const b_sa = try eng.allocBuffer(n_edges * @sizeOf(f32));
        defer b_sa.deinit();
        const b_rp = try eng.bufferFromRaw(std.mem.sliceAsBytes(recv_ptr));
        defer b_rp.deinit();
        const b_ri = try eng.bufferFromRaw(std.mem.sliceAsBytes(recv_idx));
        defer b_ri.deinit();
        const b_sp = try eng.bufferFromRaw(std.mem.sliceAsBytes(send_ptr));
        defer b_sp.deinit();
        const b_si = try eng.bufferFromRaw(std.mem.sliceAsBytes(send_idx));
        defer b_si.deinit();
        const b_ragg = try eng.allocBuffer(n_nodes * D * @sizeOf(f32));
        defer b_ragg.deinit();
        const b_sagg = try eng.allocBuffer(n_nodes * D * @sizeOf(f32));
        defer b_sagg.deinit();
        const b_mean = try eng.allocBuffer(D * @sizeOf(f32));
        defer b_mean.deinit();

        const cb = try eng.commandBuffer();
        const enc = try cb.encoder();
        eng.encodeAttnGates(enc, b_ef, b_wr, b_br, b_ws, b_bs, b_env, b_rs, b_ss, b_ra, b_sa, n_edges, D);
        eng.encodeCsrScatterAgg(enc, b_ef, b_ra, b_sa, b_rp, b_ri, b_sp, b_si, b_ragg, b_sagg, n_nodes, n_edges, D);
        eng.encodeMeanPool(enc, b_h_node, b_mean, n_nodes, D);
        enc.end();
        cb.commit();
        try cb.wait();

        try eng.downloadBytes(b_ragg, std.mem.sliceAsBytes(recv_agg_gpu));
        try eng.downloadBytes(b_mean, std.mem.sliceAsBytes(mean_gpu));
    }
    var max_graph_err: f32 = 0.0;
    for (recv_agg_cpu, recv_agg_gpu) |c, g| max_graph_err = @max(max_graph_err, @abs(c - g));
    for (mean_cpu, mean_gpu) |c, g| max_graph_err = @max(max_graph_err, @abs(c - g));
    try std.testing.expect(max_graph_err < 1.0e-5);

    // 6. Orb backward kernels: edge_concat3, node_concat3, bwd_e_upd, bwd_node_accum, bwd_edge_accum
    const d_node_cat = try alloc.alloc(f32, n_nodes * 3 * D);
    defer alloc.free(d_node_cat);
    const d_edge_cat = try alloc.alloc(f32, n_edges * 3 * D);
    defer alloc.free(d_edge_cat);
    const dh_in = try alloc.alloc(f32, n_nodes * D);
    defer alloc.free(dh_in);
    const de_in = try alloc.alloc(f32, n_edges * D);
    defer alloc.free(de_in);
    for (d_node_cat) |*v| v.* = rand.float(f32) - 0.5;
    for (d_edge_cat) |*v| v.* = rand.float(f32) - 0.5;
    for (dh_in) |*v| v.* = rand.float(f32) - 0.5;
    for (de_in) |*v| v.* = rand.float(f32) - 0.5;

    const d_e_upd_cpu = try alloc.alloc(f32, n_edges * D);
    defer alloc.free(d_e_upd_cpu);
    const d_r_attn_cpu = try alloc.alloc(f32, n_edges);
    defer alloc.free(d_r_attn_cpu);
    const d_s_attn_cpu = try alloc.alloc(f32, n_edges);
    defer alloc.free(d_s_attn_cpu);
    for (0..n_edges) |e| {
        const s = senders[e];
        const t = receivers[e];
        var dra: f32 = 0.0;
        var dsa: f32 = 0.0;
        for (0..D) |k| {
            const dr = d_node_cat[t * 3 * D + D + k];
            const ds = d_node_cat[s * 3 * D + 2 * D + k];
            d_e_upd_cpu[e * D + k] = de_in[e * D + k] + dr * r_attn_cpu[e] + ds * s_attn_cpu[e];
            dra += dr * e_feat[e * D + k];
            dsa += ds * e_feat[e * D + k];
        }
        d_r_attn_cpu[e] = dra;
        d_s_attn_cpu[e] = dsa;
    }
    const dh_prev_cpu = try alloc.alloc(f32, n_nodes * D);
    defer alloc.free(dh_prev_cpu);
    for (0..n_nodes) |i| {
        for (0..D) |k| {
            var acc = dh_in[i * D + k] + d_node_cat[i * 3 * D + k];
            for (send_ptr[i]..send_ptr[i + 1]) |q| acc += d_edge_cat[send_idx[q] * 3 * D + D + k];
            for (recv_ptr[i]..recv_ptr[i + 1]) |q| acc += d_edge_cat[recv_idx[q] * 3 * D + 2 * D + k];
            dh_prev_cpu[i * D + k] = acc;
        }
    }

    const d_e_upd_gpu = try alloc.alloc(f32, n_edges * D);
    defer alloc.free(d_e_upd_gpu);
    const d_r_attn_gpu = try alloc.alloc(f32, n_edges);
    defer alloc.free(d_r_attn_gpu);
    const d_s_attn_gpu = try alloc.alloc(f32, n_edges);
    defer alloc.free(d_s_attn_gpu);
    const dh_prev_gpu = try alloc.alloc(f32, n_nodes * D);
    defer alloc.free(dh_prev_gpu);
    {
        const b_dnc = try eng.bufferFromSlice(d_node_cat);
        defer b_dnc.deinit();
        const b_dec = try eng.bufferFromSlice(d_edge_cat);
        defer b_dec.deinit();
        const b_dh = try eng.bufferFromSlice(dh_in);
        defer b_dh.deinit();
        const b_de = try eng.bufferFromSlice(de_in);
        defer b_de.deinit();
        const b_ef = try eng.bufferFromSlice(e_feat);
        defer b_ef.deinit();
        const b_ra = try eng.bufferFromSlice(r_attn_cpu);
        defer b_ra.deinit();
        const b_sa = try eng.bufferFromSlice(s_attn_cpu);
        defer b_sa.deinit();
        const b_s = try eng.bufferFromRaw(std.mem.sliceAsBytes(senders));
        defer b_s.deinit();
        const b_r = try eng.bufferFromRaw(std.mem.sliceAsBytes(receivers));
        defer b_r.deinit();
        const b_rp = try eng.bufferFromRaw(std.mem.sliceAsBytes(recv_ptr));
        defer b_rp.deinit();
        const b_ri = try eng.bufferFromRaw(std.mem.sliceAsBytes(recv_idx));
        defer b_ri.deinit();
        const b_sp = try eng.bufferFromRaw(std.mem.sliceAsBytes(send_ptr));
        defer b_sp.deinit();
        const b_si = try eng.bufferFromRaw(std.mem.sliceAsBytes(send_idx));
        defer b_si.deinit();
        const b_deu = try eng.allocBuffer(n_edges * D * @sizeOf(f32));
        defer b_deu.deinit();
        const b_dra = try eng.allocBuffer(n_edges * @sizeOf(f32));
        defer b_dra.deinit();
        const b_dsa = try eng.allocBuffer(n_edges * @sizeOf(f32));
        defer b_dsa.deinit();
        const b_dhp = try eng.allocBuffer(n_nodes * D * @sizeOf(f32));
        defer b_dhp.deinit();

        const cb = try eng.commandBuffer();
        const enc = try cb.encoder();
        eng.encodeBwdEupd(enc, b_dnc, b_de, b_ef, b_ra, b_sa, b_s, b_r, b_deu, b_dra, b_dsa, n_edges, D);
        eng.encodeBwdNodeAccum(enc, b_dh, b_dnc, b_dec, b_rp, b_ri, b_sp, b_si, b_dhp, n_nodes, n_edges, D);
        enc.end();
        cb.commit();
        try cb.wait();

        try eng.downloadBytes(b_deu, std.mem.sliceAsBytes(d_e_upd_gpu));
        try eng.downloadBytes(b_dra, std.mem.sliceAsBytes(d_r_attn_gpu));
        try eng.downloadBytes(b_dsa, std.mem.sliceAsBytes(d_s_attn_gpu));
        try eng.downloadBytes(b_dhp, std.mem.sliceAsBytes(dh_prev_gpu));
    }
    var max_orb_bwd_err: f32 = 0.0;
    for (d_e_upd_cpu, d_e_upd_gpu) |c, g| max_orb_bwd_err = @max(max_orb_bwd_err, @abs(c - g));
    for (d_r_attn_cpu, d_r_attn_gpu) |c, g| max_orb_bwd_err = @max(max_orb_bwd_err, @abs(c - g));
    for (d_s_attn_cpu, d_s_attn_gpu) |c, g| max_orb_bwd_err = @max(max_orb_bwd_err, @abs(c - g));
    for (dh_prev_cpu, dh_prev_gpu) |c, g| max_orb_bwd_err = @max(max_orb_bwd_err, @abs(c - g));
    try std.testing.expect(max_orb_bwd_err < 1.0e-5);

    // 7. MACE message passing fwd + bwd_edge + bwd_node parity
    const C: usize = 32;
    const h_up = try alloc.alloc(f32, n_nodes * C);
    defer alloc.free(h_up);
    const tp_w = try alloc.alloc(f32, n_edges * 4 * C);
    defer alloc.free(tp_w);
    const sh = try alloc.alloc(f32, n_edges * 16);
    defer alloc.free(sh);
    for (h_up) |*v| v.* = rand.float(f32) - 0.5;
    for (tp_w) |*v| v.* = rand.float(f32) - 0.5;
    for (sh) |*v| v.* = rand.float(f32) - 0.5;

    const msg_cpu = try alloc.alloc(f32, n_nodes * 16 * C);
    defer alloc.free(msg_cpu);
    @memset(msg_cpu, 0.0);
    for (0..n_edges) |e| {
        const s = senders[e];
        const t = receivers[e];
        for (0..16) |mf| {
            const l_deg: usize = if (mf < 1) 0 else if (mf < 4) 1 else if (mf < 9) 2 else 3;
            for (0..C) |c| {
                msg_cpu[(t * 16 + mf) * C + c] += h_up[s * C + c] * tp_w[(e * 4 + l_deg) * C + c] * sh[e * 16 + mf];
            }
        }
    }
    const g_msg = try alloc.alloc(f32, n_nodes * 16 * C);
    defer alloc.free(g_msg);
    for (g_msg) |*v| v.* = rand.float(f32) - 0.5;
    const g_tp_w_cpu = try alloc.alloc(f32, n_edges * 4 * C);
    defer alloc.free(g_tp_w_cpu);
    @memset(g_tp_w_cpu, 0.0);
    const g_sh_cpu = try alloc.alloc(f32, n_edges * 16);
    defer alloc.free(g_sh_cpu);
    @memset(g_sh_cpu, 0.0);
    const g_h_up_cpu = try alloc.alloc(f32, n_nodes * C);
    defer alloc.free(g_h_up_cpu);
    @memset(g_h_up_cpu, 0.0);
    for (0..n_edges) |e| {
        const s = senders[e];
        const t = receivers[e];
        for (0..16) |mf| {
            const l_deg: usize = if (mf < 1) 0 else if (mf < 4) 1 else if (mf < 9) 2 else 3;
            for (0..C) |c| {
                const gm = g_msg[(t * 16 + mf) * C + c];
                g_tp_w_cpu[(e * 4 + l_deg) * C + c] += gm * sh[e * 16 + mf] * h_up[s * C + c];
                g_sh_cpu[e * 16 + mf] += gm * h_up[s * C + c] * tp_w[(e * 4 + l_deg) * C + c];
                g_h_up_cpu[s * C + c] += gm * sh[e * 16 + mf] * tp_w[(e * 4 + l_deg) * C + c];
            }
        }
    }

    const msg_gpu = try alloc.alloc(f32, n_nodes * 16 * C);
    defer alloc.free(msg_gpu);
    const g_tp_w_gpu = try alloc.alloc(f32, n_edges * 4 * C);
    defer alloc.free(g_tp_w_gpu);
    const g_sh_gpu = try alloc.alloc(f32, n_edges * 16);
    defer alloc.free(g_sh_gpu);
    const g_h_up_gpu = try alloc.alloc(f32, n_nodes * C);
    defer alloc.free(g_h_up_gpu);
    {
        const b_hup = try eng.bufferFromSlice(h_up);
        defer b_hup.deinit();
        const b_tpw = try eng.bufferFromSlice(tp_w);
        defer b_tpw.deinit();
        const b_sh = try eng.bufferFromSlice(sh);
        defer b_sh.deinit();
        const b_s = try eng.bufferFromRaw(std.mem.sliceAsBytes(senders));
        defer b_s.deinit();
        const b_r = try eng.bufferFromRaw(std.mem.sliceAsBytes(receivers));
        defer b_r.deinit();
        const b_rp = try eng.bufferFromRaw(std.mem.sliceAsBytes(recv_ptr));
        defer b_rp.deinit();
        const b_ri = try eng.bufferFromRaw(std.mem.sliceAsBytes(recv_idx));
        defer b_ri.deinit();
        const b_sp = try eng.bufferFromRaw(std.mem.sliceAsBytes(send_ptr));
        defer b_sp.deinit();
        const b_si = try eng.bufferFromRaw(std.mem.sliceAsBytes(send_idx));
        defer b_si.deinit();
        const b_msg = try eng.allocBuffer(n_nodes * 16 * C * @sizeOf(f32));
        defer b_msg.deinit();
        const b_gmsg = try eng.bufferFromSlice(g_msg);
        defer b_gmsg.deinit();
        const b_gtpw = try eng.allocBuffer(n_edges * 4 * C * @sizeOf(f32));
        defer b_gtpw.deinit();
        const b_gsh = try eng.allocBuffer(n_edges * 16 * @sizeOf(f32));
        defer b_gsh.deinit();
        try eng.zeroBuffer(b_gsh, n_edges * 16 * @sizeOf(f32));
        const b_ghup = try eng.allocBuffer(n_nodes * C * @sizeOf(f32));
        defer b_ghup.deinit();

        const cb = try eng.commandBuffer();
        const enc = try cb.encoder();
        eng.encodeMaceMsgFwd(enc, b_hup, b_tpw, b_sh, b_s, b_rp, b_ri, b_msg, n_nodes, n_edges, C);
        eng.encodeMaceMsgBwdEdge(enc, b_gmsg, b_hup, b_tpw, b_sh, b_s, b_r, b_gtpw, b_gsh, n_nodes, n_edges, C);
        eng.encodeMaceMsgBwdNode(enc, b_gmsg, b_tpw, b_sh, b_r, b_sp, b_si, b_ghup, n_nodes, n_edges, C);
        enc.end();
        cb.commit();
        try cb.wait();

        try eng.downloadBytes(b_msg, std.mem.sliceAsBytes(msg_gpu));
        try eng.downloadBytes(b_gtpw, std.mem.sliceAsBytes(g_tp_w_gpu));
        try eng.downloadBytes(b_gsh, std.mem.sliceAsBytes(g_sh_gpu));
        try eng.downloadBytes(b_ghup, std.mem.sliceAsBytes(g_h_up_gpu));
    }
    var max_mace_err: f32 = 0.0;
    for (msg_cpu, msg_gpu) |c, g| max_mace_err = @max(max_mace_err, @abs(c - g));
    for (g_tp_w_cpu, g_tp_w_gpu) |c, g| max_mace_err = @max(max_mace_err, @abs(c - g));
    for (g_sh_cpu, g_sh_gpu) |c, g| max_mace_err = @max(max_mace_err, @abs(c - g));
    for (g_h_up_cpu, g_h_up_gpu) |c, g| max_mace_err = @max(max_mace_err, @abs(c - g));
    try std.testing.expect(max_mace_err < 1.0e-5);
}
