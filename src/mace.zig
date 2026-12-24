//! Pure-Zig MACE (`ScaleShiftMACE`, `max_L=0`, `l_max=3`, `correlation=3`) MLIP engine
//! supporting both **Egret-1S** (`rowansci/egret-public`, MIT license) and
//! **MACE-OFF23-small** (`ACEsuit/mace-off`), with CPU SIMD/AMX + Apple Metal GPU
//! acceleration (persistent weights & batched command buffers) and exact analytical
//! reverse-mode VJP forces.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const graph_mod = @import("graph.zig");
const cpu = @import("cpu_backend.zig");
const metal = @import("metal_backend.zig");
const orb = @import("orb.zig");

const l_offsets = [4]usize{ 0, 1, 4, 9 };
const l_counts = [4]usize{ 1, 3, 5, 7 };

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn siluBwd(x: f32, dy: f32) f32 {
    const sig = 1.0 / (1.0 + @exp(-x));
    return dy * sig * (1.0 + x * (1.0 - sig));
}

/// e3nn `normalization="component"`, `y`-polar axis real spherical harmonics for l = 0..3.
fn e3nnShL3(x: f32, y: f32, z: f32, out: *[16]f32) void {
    const r2 = x * x + y * y + z * z;
    const s3: f32 = @sqrt(3.0);
    const s5: f32 = @sqrt(5.0);
    const s7: f32 = @sqrt(7.0);
    const s15: f32 = @sqrt(15.0);
    const s105: f32 = @sqrt(105.0);
    const s21_8: f32 = @sqrt(21.0 / 8.0);
    const s35_8: f32 = @sqrt(35.0 / 8.0);

    out[0] = 1.0;
    out[1] = s3 * x;
    out[2] = s3 * y;
    out[3] = s3 * z;
    out[4] = s15 * x * z;
    out[5] = s15 * x * y;
    out[6] = 0.5 * s5 * (3.0 * y * y - r2);
    out[7] = s15 * y * z;
    out[8] = 0.5 * s15 * (z * z - x * x);
    out[9] = s35_8 * x * (3.0 * z * z - x * x);
    out[10] = s105 * x * y * z;
    out[11] = s21_8 * x * (5.0 * y * y - r2);
    out[12] = 0.5 * s7 * y * (5.0 * y * y - 3.0 * r2);
    out[13] = s21_8 * z * (5.0 * y * y - r2);
    out[14] = 0.5 * s105 * y * (z * z - x * x);
    out[15] = s35_8 * z * (z * z - 3.0 * x * x);
}

/// Exact analytical gradient `(dE/dx, dE/dy, dE/dz)` of `e3nnShL3` treating `r2 = x^2 + y^2 + z^2`.
fn e3nnShL3Bwd(x: f32, y: f32, z: f32, g: *const [16]f32) [3]f32 {
    const r2 = x * x + y * y + z * z;
    const s3: f32 = @sqrt(3.0);
    const s5: f32 = @sqrt(5.0);
    const s7: f32 = @sqrt(7.0);
    const s15: f32 = @sqrt(15.0);
    const s105: f32 = @sqrt(105.0);
    const s21_8: f32 = @sqrt(21.0 / 8.0);
    const s35_8: f32 = @sqrt(35.0 / 8.0);

    var gx: f32 = 0.0;
    var gy: f32 = 0.0;
    var gz: f32 = 0.0;
    var gr2: f32 = 0.0;

    // l=1
    gx += g[1] * s3;
    gy += g[2] * s3;
    gz += g[3] * s3;

    // l=2
    gx += g[4] * s15 * z;
    gz += g[4] * s15 * x;

    gx += g[5] * s15 * y;
    gy += g[5] * s15 * x;

    gy += g[6] * 0.5 * s5 * (6.0 * y);
    gr2 += g[6] * (-0.5 * s5);

    gy += g[7] * s15 * z;
    gz += g[7] * s15 * y;

    gz += g[8] * s15 * z;
    gx -= g[8] * s15 * x;

    // l=3
    gx += g[9] * s35_8 * (3.0 * z * z - 3.0 * x * x);
    gz += g[9] * s35_8 * (6.0 * x * z);

    gx += g[10] * s105 * y * z;
    gy += g[10] * s105 * x * z;
    gz += g[10] * s105 * x * y;

    gx += g[11] * s21_8 * (5.0 * y * y - r2);
    gy += g[11] * s21_8 * (10.0 * x * y);
    gr2 += g[11] * (-s21_8 * x);

    gy += g[12] * 0.5 * s7 * (15.0 * y * y - 3.0 * r2);
    gr2 += g[12] * (-1.5 * s7 * y);

    gz += g[13] * s21_8 * (5.0 * y * y - r2);
    gy += g[13] * s21_8 * (10.0 * z * y);
    gr2 += g[13] * (-s21_8 * z);

    gy += g[14] * 0.5 * s105 * (z * z - x * x);
    gz += g[14] * s105 * y * z;
    gx -= g[14] * s105 * y * x;

    gz += g[15] * s35_8 * (3.0 * z * z - 3.0 * x * x);
    gx -= g[15] * s35_8 * (6.0 * z * x);

    gx += gr2 * (2.0 * x);
    gy += gr2 * (2.0 * y);
    gz += gr2 * (2.0 * z);
    return .{ gx, gy, gz };
}

fn polyCutoff(d: f32, r_max: f32, p: f32) struct { val: f32, deriv: f32 } {
    if (d >= r_max) return .{ .val = 0.0, .deriv = 0.0 };
    const u = d / r_max;
    const upm1 = std.math.pow(f32, u, p - 1.0);
    const up = upm1 * u;
    const up1 = up * u;
    const up2 = up1 * u;
    const c1 = 0.5 * (p + 1.0) * (p + 2.0);
    const c2 = p * (p + 2.0);
    const c3 = 0.5 * p * (p + 1.0);
    const val = 1.0 - c1 * up + c2 * up1 - c3 * up2;
    const du = (-c1 * p + c2 * (p + 1.0) * u - c3 * (p + 2.0) * u * u) * upm1;
    return .{ .val = val, .deriv = du / r_max };
}

const U1Entry = struct { m1: u8, k: u8, val: f32 };
const U2Entry = struct { m1: u8, m2: u8, k: u8, val: f32 };
const U3Entry = struct { m1: u8, m2: u8, m3: u8, k: u8, val: f32 };

const Mat = struct {
    out_dim: usize,
    in_dim: usize,
    data: []f32, // [out_dim, in_dim]
    gpu_w: ?metal.Buffer = null,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, name: []const u8) !Mat {
        const info = store.get(name) orelse return error.MissingTensor;
        if (info.ndim != 2) return error.ShapeMismatch;
        const data = try store.loadF32Alloc(alloc, name);
        errdefer alloc.free(data);
        return .{
            .out_dim = info.shape[0],
            .in_dim = info.shape[1],
            .data = data,
            .gpu_w = if (gpu) |g| try g.bufferFromSlice(data) else null,
        };
    }

    fn deinit(self: *Mat, alloc: Allocator) void {
        if (self.gpu_w) |b| b.deinit();
        alloc.free(self.data);
        self.* = undefined;
    }
};

const InteractionLayer = struct {
    avg_num_neighbors: f32,
    linear_up: Mat, // [C, C]
    fcn: []Mat, // [4] layers: 8->64->64->64->384
    linear: []f32, // [4, C, C]
    skip_tp: []f32, // layer 0: [4, Z, C, C], layer 1: [Z, C, C]
    has_residual: bool,

    // Symmetric contraction
    w1: []f32, // [Z, 1, C]
    w2: []f32, // [Z, 4, C]
    w3: []f32, // [Z, 23, C]
    uc1: []U1Entry,
    uc2: []U2Entry,
    uc3: []U3Entry,
    prod_linear: Mat, // [C, C]

    // Persistent GPU-resident copies (uploaded once at load)
    gpu_linear: ?metal.Buffer = null,
    gpu_skip_tp: ?metal.Buffer = null,
    gpu_w1: ?metal.Buffer = null,
    gpu_w2: ?metal.Buffer = null,
    gpu_w3: ?metal.Buffer = null,
    gpu_u1_idx: ?metal.Buffer = null,
    gpu_u1_val: ?metal.Buffer = null,
    gpu_u2_idx: ?metal.Buffer = null,
    gpu_u2_val: ?metal.Buffer = null,
    gpu_u3_idx: ?metal.Buffer = null,
    gpu_u3_val: ?metal.Buffer = null,

    fn load(
        alloc: Allocator,
        store: *const st.Store,
        gpu: ?*const metal.Engine,
        idx: usize,
        fcn_layers: usize,
        avg_nbr: f32,
    ) !InteractionLayer {
        var kb: [128]u8 = undefined;
        var linear_up = try Mat.load(alloc, store, gpu, try std.fmt.bufPrint(&kb, "inter.{d}.linear_up", .{idx}));
        errdefer linear_up.deinit(alloc);

        const fcn = try alloc.alloc(Mat, fcn_layers);
        errdefer alloc.free(fcn);
        var loaded_f: usize = 0;
        errdefer for (fcn[0..loaded_f]) |*m| m.deinit(alloc);
        for (0..fcn_layers) |fi| {
            fcn[fi] = try Mat.load(alloc, store, gpu, try std.fmt.bufPrint(&kb, "inter.{d}.fcn.{d}", .{ idx, fi }));
            loaded_f += 1;
        }

        const linear = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "inter.{d}.linear", .{idx}));
        errdefer alloc.free(linear);
        const sk_name = try std.fmt.bufPrint(&kb, "inter.{d}.skip_tp", .{idx});
        const sk_info = store.get(sk_name) orelse return error.MissingTensor;
        const skip_tp = try store.loadF32Alloc(alloc, sk_name);
        errdefer alloc.free(skip_tp);
        const has_residual = (sk_info.ndim == 3);

        const w1 = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "prod.{d}.w1", .{idx}));
        errdefer alloc.free(w1);
        const w2 = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "prod.{d}.w2", .{idx}));
        errdefer alloc.free(w2);
        const w3 = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "prod.{d}.w3", .{idx}));
        errdefer alloc.free(w3);

        const uc1 = try loadU1(alloc, store, idx);
        errdefer alloc.free(uc1);
        const uc2 = try loadU2(alloc, store, idx);
        errdefer alloc.free(uc2);
        const uc3 = try loadU3(alloc, store, idx);
        errdefer alloc.free(uc3);

        var prod_linear = try Mat.load(alloc, store, gpu, try std.fmt.bufPrint(&kb, "prod.{d}.linear", .{idx}));
        errdefer prod_linear.deinit(alloc);

        var layer: InteractionLayer = .{
            .avg_num_neighbors = avg_nbr,
            .linear_up = linear_up,
            .fcn = fcn,
            .linear = linear,
            .skip_tp = skip_tp,
            .has_residual = has_residual,
            .w1 = w1,
            .w2 = w2,
            .w3 = w3,
            .uc1 = uc1,
            .uc2 = uc2,
            .uc3 = uc3,
            .prod_linear = prod_linear,
        };
        if (gpu) |g| {
            layer.gpu_linear = try g.bufferFromSlice(linear);
            layer.gpu_skip_tp = try g.bufferFromSlice(skip_tp);
            layer.gpu_w1 = try g.bufferFromSlice(w1);
            layer.gpu_w2 = try g.bufferFromSlice(w2);
            layer.gpu_w3 = try g.bufferFromSlice(w3);
            layer.gpu_u1_idx = try uploadU1Idx(alloc, g, uc1);
            layer.gpu_u1_val = try uploadUVal(alloc, g, U1Entry, uc1);
            layer.gpu_u2_idx = try uploadU2Idx(alloc, g, uc2);
            layer.gpu_u2_val = try uploadUVal(alloc, g, U2Entry, uc2);
            layer.gpu_u3_idx = try uploadU3Idx(alloc, g, uc3);
            layer.gpu_u3_val = try uploadUVal(alloc, g, U3Entry, uc3);
        }
        return layer;
    }

    fn deinit(self: *InteractionLayer, alloc: Allocator) void {
        if (self.gpu_u3_val) |b| b.deinit();
        if (self.gpu_u3_idx) |b| b.deinit();
        if (self.gpu_u2_val) |b| b.deinit();
        if (self.gpu_u2_idx) |b| b.deinit();
        if (self.gpu_u1_val) |b| b.deinit();
        if (self.gpu_u1_idx) |b| b.deinit();
        if (self.gpu_w3) |b| b.deinit();
        if (self.gpu_w2) |b| b.deinit();
        if (self.gpu_w1) |b| b.deinit();
        if (self.gpu_skip_tp) |b| b.deinit();
        if (self.gpu_linear) |b| b.deinit();
        self.prod_linear.deinit(alloc);
        alloc.free(self.uc3);
        alloc.free(self.uc2);
        alloc.free(self.uc1);
        alloc.free(self.w3);
        alloc.free(self.w2);
        alloc.free(self.w1);
        alloc.free(self.skip_tp);
        alloc.free(self.linear);
        for (self.fcn) |*m| m.deinit(alloc);
        alloc.free(self.fcn);
        self.linear_up.deinit(alloc);
        self.* = undefined;
    }
};

fn readI32Slice(store: *const st.Store, name: []const u8) ![]const u8 {
    const info = store.get(name) orelse return error.MissingTensor;
    return store.rawBytes(info);
}

fn loadU1(alloc: Allocator, store: *const st.Store, idx: usize) ![]U1Entry {
    var kb: [128]u8 = undefined;
    const raw_i = try readI32Slice(store, try std.fmt.bufPrint(&kb, "prod.{d}.u1_idx", .{idx}));
    const vals = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "prod.{d}.u1_val", .{idx}));
    defer alloc.free(vals);
    const out = try alloc.alloc(U1Entry, vals.len);
    for (0..vals.len) |i| {
        const m1 = std.mem.readInt(i32, raw_i[(i * 2 + 0) * 4 ..][0..4], .little);
        const k = std.mem.readInt(i32, raw_i[(i * 2 + 1) * 4 ..][0..4], .little);
        out[i] = .{ .m1 = @intCast(m1), .k = @intCast(k), .val = vals[i] };
    }
    return out;
}

fn loadU2(alloc: Allocator, store: *const st.Store, idx: usize) ![]U2Entry {
    var kb: [128]u8 = undefined;
    const raw_i = try readI32Slice(store, try std.fmt.bufPrint(&kb, "prod.{d}.u2_idx", .{idx}));
    const vals = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "prod.{d}.u2_val", .{idx}));
    defer alloc.free(vals);
    const out = try alloc.alloc(U2Entry, vals.len);
    for (0..vals.len) |i| {
        const m1 = std.mem.readInt(i32, raw_i[(i * 3 + 0) * 4 ..][0..4], .little);
        const m2 = std.mem.readInt(i32, raw_i[(i * 3 + 1) * 4 ..][0..4], .little);
        const k = std.mem.readInt(i32, raw_i[(i * 3 + 2) * 4 ..][0..4], .little);
        out[i] = .{ .m1 = @intCast(m1), .m2 = @intCast(m2), .k = @intCast(k), .val = vals[i] };
    }
    return out;
}

fn loadU3(alloc: Allocator, store: *const st.Store, idx: usize) ![]U3Entry {
    var kb: [128]u8 = undefined;
    const raw_i = try readI32Slice(store, try std.fmt.bufPrint(&kb, "prod.{d}.u3_idx", .{idx}));
    const vals = try store.loadF32Alloc(alloc, try std.fmt.bufPrint(&kb, "prod.{d}.u3_val", .{idx}));
    defer alloc.free(vals);
    const out = try alloc.alloc(U3Entry, vals.len);
    for (0..vals.len) |i| {
        const m1 = std.mem.readInt(i32, raw_i[(i * 4 + 0) * 4 ..][0..4], .little);
        const m2 = std.mem.readInt(i32, raw_i[(i * 4 + 1) * 4 ..][0..4], .little);
        const m3 = std.mem.readInt(i32, raw_i[(i * 4 + 2) * 4 ..][0..4], .little);
        const k = std.mem.readInt(i32, raw_i[(i * 4 + 3) * 4 ..][0..4], .little);
        out[i] = .{ .m1 = @intCast(m1), .m2 = @intCast(m2), .m3 = @intCast(m3), .k = @intCast(k), .val = vals[i] };
    }
    return out;
}

fn uploadU1Idx(alloc: Allocator, g: *const metal.Engine, entries: []const U1Entry) !metal.Buffer {
    const packed_arr = try alloc.alloc(u32, entries.len * 4);
    defer alloc.free(packed_arr);
    for (entries, 0..) |e, i| {
        packed_arr[i * 4 + 0] = e.m1;
        packed_arr[i * 4 + 1] = e.k;
        packed_arr[i * 4 + 2] = 0;
        packed_arr[i * 4 + 3] = 0;
    }
    return g.bufferFromRaw(std.mem.sliceAsBytes(packed_arr));
}

fn uploadU2Idx(alloc: Allocator, g: *const metal.Engine, entries: []const U2Entry) !metal.Buffer {
    const packed_arr = try alloc.alloc(u32, entries.len * 4);
    defer alloc.free(packed_arr);
    for (entries, 0..) |e, i| {
        packed_arr[i * 4 + 0] = e.m1;
        packed_arr[i * 4 + 1] = e.m2;
        packed_arr[i * 4 + 2] = e.k;
        packed_arr[i * 4 + 3] = 0;
    }
    return g.bufferFromRaw(std.mem.sliceAsBytes(packed_arr));
}

fn uploadU3Idx(alloc: Allocator, g: *const metal.Engine, entries: []const U3Entry) !metal.Buffer {
    const packed_arr = try alloc.alloc(u32, entries.len * 4);
    defer alloc.free(packed_arr);
    for (entries, 0..) |e, i| {
        packed_arr[i * 4 + 0] = e.m1;
        packed_arr[i * 4 + 1] = e.m2;
        packed_arr[i * 4 + 2] = e.m3;
        packed_arr[i * 4 + 3] = e.k;
    }
    return g.bufferFromRaw(std.mem.sliceAsBytes(packed_arr));
}

fn uploadUVal(alloc: Allocator, g: *const metal.Engine, comptime T: type, entries: []const T) !metal.Buffer {
    const vals = try alloc.alloc(f32, entries.len);
    defer alloc.free(vals);
    for (entries, 0..) |e, i| vals[i] = e.val;
    return g.bufferFromSlice(vals);
}

fn buildCsr(arena: Allocator, n_nodes: usize, indices: []const u32) !struct { ptr: []u32, idx: []u32 } {
    const ptr = try arena.alloc(u32, n_nodes + 1);
    @memset(ptr, 0);
    for (indices) |ni| ptr[ni + 1] += 1;
    for (0..n_nodes) |i| ptr[i + 1] += ptr[i];
    const cursor = try arena.alloc(u32, n_nodes);
    @memcpy(cursor, ptr[0..n_nodes]);
    const idx = try arena.alloc(u32, indices.len);
    for (indices, 0..) |ni, e| {
        const pos = cursor[ni];
        idx[pos] = @intCast(e);
        cursor[ni] = pos + 1;
    }
    return .{ .ptr = ptr, .idx = idx };
}

const GpuLayerScratch = struct {
    h_in: metal.ScratchBuf = .{},
    h_up: metal.ScratchBuf = .{},
    tp_w: metal.ScratchBuf = .{},
    fcn_pa: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    fcn_act: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    msg_raw: metal.ScratchBuf = .{},
    a_basis: metal.ScratchBuf = .{},
    prod_raw: metal.ScratchBuf = .{},
    h_next: metal.ScratchBuf = .{},

    fn deinit(self: *GpuLayerScratch) void {
        self.h_next.deinit();
        self.prod_raw.deinit();
        self.a_basis.deinit();
        self.msg_raw.deinit();
        for (&self.fcn_act) |*b| b.deinit();
        for (&self.fcn_pa) |*b| b.deinit();
        self.tp_w.deinit();
        self.h_up.deinit();
        self.h_in.deinit();
    }
};

const GpuFcnScratch = struct {
    senders: metal.ScratchBuf = .{},
    receivers: metal.ScratchBuf = .{},
    recv_ptr: metal.ScratchBuf = .{},
    recv_idx: metal.ScratchBuf = .{},
    send_ptr: metal.ScratchBuf = .{},
    send_idx: metal.ScratchBuf = .{},
    type_idx: metal.ScratchBuf = .{},
    edge_sh: metal.ScratchBuf = .{},
    edge_rbf: metal.ScratchBuf = .{},
    layers: [2]GpuLayerScratch = .{ .{}, .{} },
    // Backward scratch
    g_h_next: metal.ScratchBuf = .{},
    g_h_in: metal.ScratchBuf = .{},
    g_prod: metal.ScratchBuf = .{},
    g_a_basis: metal.ScratchBuf = .{},
    g_msg: metal.ScratchBuf = .{},
    g_tp_w: metal.ScratchBuf = .{},
    g_h_up: metal.ScratchBuf = .{},
    g_edge_sh: metal.ScratchBuf = .{},
    g_edge_rbf: metal.ScratchBuf = .{},
    g_rbf_tmp: metal.ScratchBuf = .{},
    g_fcn_a: metal.ScratchBuf = .{},
    g_fcn_b: metal.ScratchBuf = .{},

    fn deinit(self: *GpuFcnScratch) void {
        self.g_fcn_b.deinit();
        self.g_fcn_a.deinit();
        self.g_rbf_tmp.deinit();
        self.g_edge_rbf.deinit();
        self.g_edge_sh.deinit();
        self.g_h_up.deinit();
        self.g_tp_w.deinit();
        self.g_msg.deinit();
        self.g_a_basis.deinit();
        self.g_prod.deinit();
        self.g_h_in.deinit();
        self.g_h_next.deinit();
        for (&self.layers) |*l| l.deinit();
        self.edge_rbf.deinit();
        self.edge_sh.deinit();
        self.type_idx.deinit();
        self.send_idx.deinit();
        self.send_ptr.deinit();
        self.recv_idx.deinit();
        self.recv_ptr.deinit();
        self.receivers.deinit();
        self.senders.deinit();
    }
};

const FcnTape = struct {
    inputs: [][]f32,
    pre_acts: [][]f32,
};

const LayerTape = struct {
    h_in: []f32, // [N, C]
    h_up: []f32, // [N, C]
    tp_w: []f32, // [E, 4*C]
    fcn_tape: FcnTape,
    msg_raw: []f32, // [N, 16, C]
    a_basis: []f32, // [N, 16, C]
    sc: ?[]f32, // [N, C]
    prod_raw: []f32, // [N, C]
};

pub const MaceModel = struct {
    allocator: Allocator,
    model_name: [64]u8 = undefined,
    model_name_len: usize = 0,
    pool: *cpu.Pool,
    gpu: ?metal.Engine,
    gpu_ws: ?*GpuFcnScratch,
    use_gpu: bool,

    r_max: f32,
    n_elem: usize,
    C: usize,
    n_rbf: usize,
    ro1_hidden: usize,
    bessel_prefactor: f32,
    cutoff_p: f32,
    act_scale: f32,
    scale: f64,
    shift: f64,

    atomic_numbers: []i32,
    z_to_idx: [120]i16,
    atomic_energies: []f64,
    bessel_weights: []f32,
    node_emb: []f32, // [Z, C]
    layers: []InteractionLayer,
    ro0_w: []f32, // [C]
    ro1_l1: Mat, // [H, C]
    ro1_l2: []f32, // [H]

    pub fn load(allocator: Allocator, weights_path: []const u8, backend: orb.Backend) !MaceModel {
        var store = try st.Store.open(allocator, weights_path);
        defer store.deinit();

        const r_max = parseMetaF32(&store, "r_max", 4.5);
        const n_inter = parseMetaUsize(&store, "num_interactions", 2);
        const n_elem = parseMetaUsize(&store, "num_elements", 10);
        const C = parseMetaUsize(&store, "channels", 96);
        const n_rbf = parseMetaUsize(&store, "num_rbf", 8);
        const ro1_hidden = parseMetaUsize(&store, "ro1_hidden", 48);
        const fcn_layers = parseMetaUsize(&store, "fcn_layers", 4);
        const bessel_pref = parseMetaF32(&store, "bessel_prefactor", 2.0 / 3.0);
        const cutoff_p = parseMetaF32(&store, "cutoff_p", 5.0);
        const act_scale = parseMetaF32(&store, "act_scale", 1.679176792399);
        const scale = parseMetaF64(&store, "scale", 1.0);
        const shift = parseMetaF64(&store, "shift", 0.0);

        const pool = try cpu.Pool.create(0);
        errdefer pool.destroy();

        const want_gpu = switch (backend) {
            .cpu => false,
            .gpu => true,
            .auto => metal.enabled,
        };
        var gpu_opt: ?metal.Engine = if (want_gpu) metal.Engine.open() else null;
        if (backend == .gpu and gpu_opt == null) return error.MetalUnavailable;
        errdefer if (gpu_opt) |*g| g.deinit();
        const gpu_ptr: ?*const metal.Engine = if (gpu_opt) |*g| g else null;

        const gpu_ws: ?*GpuFcnScratch = if (gpu_opt != null) blk: {
            const ws = try allocator.create(GpuFcnScratch);
            ws.* = .{};
            break :blk ws;
        } else null;
        errdefer if (gpu_ws) |ws| {
            ws.deinit();
            allocator.destroy(ws);
        };

        const z_raw = try readI32Slice(&store, "atomic_numbers");
        const zs = try allocator.alloc(i32, n_elem);
        errdefer allocator.free(zs);
        var z_map: [120]i16 = @splat(-1);
        for (0..n_elem) |i| {
            zs[i] = std.mem.readInt(i32, z_raw[i * 4 ..][0..4], .little);
            if (zs[i] >= 0 and zs[i] < 120) z_map[@intCast(zs[i])] = @intCast(i);
        }

        const atomic_energies = try store.loadF64Alloc(allocator, "atomic_energies");
        errdefer allocator.free(atomic_energies);
        const bessel_weights = try store.loadF32Alloc(allocator, "bessel_weights");
        errdefer allocator.free(bessel_weights);
        const node_emb = try store.loadF32Alloc(allocator, "node_emb.weight");
        errdefer allocator.free(node_emb);

        const avg_arr = try allocator.alloc(f32, n_inter);
        defer allocator.free(avg_arr);
        for (avg_arr) |*v| v.* = 15.65;
        if (store.getMeta("avg_num_neighbors")) |s| {
            var it = std.mem.splitScalar(u8, s, ',');
            var k: usize = 0;
            while (it.next()) |tok| {
                if (k >= n_inter) break;
                avg_arr[k] = std.fmt.parseFloat(f32, tok) catch 15.65;
                k += 1;
            }
        }

        const layers = try allocLayers(allocator, &store, gpu_ptr, n_inter, fcn_layers, avg_arr);
        errdefer {
            for (layers) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        const ro0_w = try store.loadF32Alloc(allocator, "ro0.weight");
        errdefer allocator.free(ro0_w);
        var ro1_l1 = try Mat.load(allocator, &store, gpu_ptr, "ro1.l1");
        errdefer ro1_l1.deinit(allocator);
        const ro1_l2 = try store.loadF32Alloc(allocator, "ro1.l2");
        errdefer allocator.free(ro1_l2);

        var res: MaceModel = .{
            .allocator = allocator,
            .pool = pool,
            .gpu = gpu_opt,
            .gpu_ws = gpu_ws,
            .use_gpu = (gpu_opt != null),
            .r_max = r_max,
            .n_elem = n_elem,
            .C = C,
            .n_rbf = n_rbf,
            .ro1_hidden = ro1_hidden,
            .bessel_prefactor = bessel_pref,
            .cutoff_p = cutoff_p,
            .act_scale = act_scale,
            .scale = scale,
            .shift = shift,
            .atomic_numbers = zs,
            .z_to_idx = z_map,
            .atomic_energies = atomic_energies,
            .bessel_weights = bessel_weights,
            .node_emb = node_emb,
            .layers = layers,
            .ro0_w = ro0_w,
            .ro1_l1 = ro1_l1,
            .ro1_l2 = ro1_l2,
        };
        const mname = store.getMeta("model_name") orelse "mace";
        res.model_name_len = @min(mname.len, res.model_name.len);
        @memcpy(res.model_name[0..res.model_name_len], mname[0..res.model_name_len]);
        return res;
    }

    pub fn modelTypeLabel(self: *const MaceModel) []const u8 {
        return self.model_name[0..self.model_name_len];
    }

    pub fn deinit(self: *MaceModel) void {
        self.allocator.free(self.ro1_l2);
        self.ro1_l1.deinit(self.allocator);
        self.allocator.free(self.ro0_w);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.node_emb);
        self.allocator.free(self.bessel_weights);
        self.allocator.free(self.atomic_energies);
        self.allocator.free(self.atomic_numbers);
        if (self.gpu_ws) |ws| {
            ws.deinit();
            self.allocator.destroy(ws);
        }
        if (self.gpu) |*g| g.deinit();
        self.pool.destroy();
        self.* = undefined;
    }

    pub fn backendName(self: *const MaceModel) []const u8 {
        if (self.use_gpu) {
            if (self.gpu) |*g| return g.name();
        }
        return "CPU (SIMD/AMX)";
    }

    fn runFcnFwd(
        self: *const MaceModel,
        arena: Allocator,
        fcn: []const Mat,
        edge_feats: []const f32,
        E: usize,
        out: []f32,
        save_tape: bool,
    ) !FcnTape {
        const n_l = fcn.len;
        // Exact CPU path (Accelerate AMX / SIMD) with exact `act_scale = 1.679176792399`.
        var inputs: [][]f32 = &.{};
        var pre_acts: [][]f32 = &.{};
        if (save_tape) {
            inputs = try arena.alloc([]f32, n_l);
            pre_acts = try arena.alloc([]f32, n_l - 1);
            inputs[0] = @constCast(edge_feats);
        }
        var cur: []const f32 = edge_feats;
        for (fcn, 0..) |*l, i| {
            const is_last = (i == n_l - 1);
            const len = E * l.out_dim;
            const buf = if (is_last) out else try arena.alloc(f32, len);
            cpu.linear(self.pool, cur, l.data, null, buf, E, l.out_dim, l.in_dim, true, 0.0, false);
            if (!is_last) {
                if (save_tape) pre_acts[i] = buf;
                const act = try arena.alloc(f32, len);
                for (0..len) |j| act[j] = silu(buf[j]) * self.act_scale;
                if (save_tape) inputs[i + 1] = act;
                cur = act;
            }
        }
        return .{ .inputs = inputs, .pre_acts = pre_acts };
    }

    fn runFcnBwd(
        self: *const MaceModel,
        arena: Allocator,
        fcn: []const Mat,
        tape: *const FcnTape,
        dy: []const f32,
        dx_out: []f32,
        E: usize,
    ) !void {
        var cur_g: []const f32 = dy;
        var li: usize = fcn.len;
        while (li > 0) {
            li -= 1;
            const l = &fcn[li];
            const dst = if (li == 0) dx_out else try arena.alloc(f32, E * l.in_dim);
            cpu.linear(self.pool, cur_g, l.data, null, dst, E, l.in_dim, l.out_dim, false, 0.0, false);
            if (li > 0) {
                const pa = tape.pre_acts[li - 1];
                for (0..dst.len) |j| dst[j] = siluBwd(pa[j], dst[j]) * self.act_scale;
                cur_g = dst;
            }
        }
    }

    pub fn eval(
        self: *const MaceModel,
        atomic_numbers: []const u8,
        coords: []const f32,
        opts: orb.EvalOptions,
    ) !orb.EvalResult {
        var timer_io: std.Io.Threaded = .init_single_threaded;
        const t0 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();

        const N = atomic_numbers.len;
        if (coords.len != N * 3) return error.ShapeMismatch;

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const C = self.C;
        const n_rbf = self.n_rbf;
        const need_vjp = opts.compute_forces;

        // Map atomic numbers -> species indices (0..n_elem-1)
        const type_idx = try arena.alloc(usize, N);
        var e_ref: f64 = 0.0;
        for (atomic_numbers, 0..) |z, i| {
            if (z >= 120 or self.z_to_idx[z] < 0) return error.UnsupportedElement;
            const ti: usize = @intCast(self.z_to_idx[z]);
            type_idx[i] = ti;
            e_ref += self.atomic_energies[ti];
        }

        const nbr = try graph_mod.buildNeighborGraph(arena, coords, N, .{
            .radius = self.r_max,
            .max_num_neighbors = 512,
            .pbc = opts.pbc,
            .cell = opts.cell,
        });
        const E = nbr.n_edges;

        // 1. Edge geometry: spherical harmonics Y[E, 16] and radial basis [E, n_rbf]
        const edge_sh = try arena.alloc(f32, E * 16);
        const edge_rbf = try arena.alloc(f32, E * n_rbf);
        const edge_u = try arena.alloc(f32, E * 3);
        const edge_env: []f32 = if (need_vjp) try arena.alloc(f32, E) else &.{};
        const edge_denv: []f32 = if (need_vjp) try arena.alloc(f32, E) else &.{};
        const edge_bessel: []f32 = if (need_vjp) try arena.alloc(f32, E * n_rbf) else &.{};

        for (0..E) |e| {
            const d = nbr.distances[e];
            const inv_d: f32 = if (d > 1.0e-12) 1.0 / d else 0.0;
            const ux = nbr.vectors[e * 3 + 0] * inv_d;
            const uy = nbr.vectors[e * 3 + 1] * inv_d;
            const uz = nbr.vectors[e * 3 + 2] * inv_d;
            edge_u[e * 3 + 0] = ux;
            edge_u[e * 3 + 1] = uy;
            edge_u[e * 3 + 2] = uz;

            var sh_loc: [16]f32 = undefined;
            e3nnShL3(ux, uy, uz, &sh_loc);
            @memcpy(edge_sh[e * 16 ..][0..16], &sh_loc);

            const cut = polyCutoff(d, self.r_max, self.cutoff_p);
            if (need_vjp) {
                edge_env[e] = cut.val;
                edge_denv[e] = cut.deriv;
            }
            for (0..n_rbf) |k| {
                const wk = self.bessel_weights[k];
                const bv = if (d > 1.0e-12) self.bessel_prefactor * @sin(wk * d) * inv_d else self.bessel_prefactor * wk;
                if (need_vjp) edge_bessel[e * n_rbf + k] = bv;
                edge_rbf[e * n_rbf + k] = bv * cut.val;
            }
        }

        // 2. Initial node embedding h_0 [N, C]
        var h_cur = try arena.alloc(f32, N * C);
        for (0..N) |i| {
            @memcpy(h_cur[i * C ..][0..C], self.node_emb[type_idx[i] * C ..][0..C]);
        }

        // 3. Interaction + Product + Readout blocks (Metal GPU single-CB per layer when enabled)
        const n_inter = self.layers.len;
        const use_mace_gpu = self.use_gpu and self.gpu_ws != null and n_inter == 2 and N >= 16 and E >= 16;
        if (use_mace_gpu) {
            const mtl = &self.gpu.?;
            const ws = self.gpu_ws.?;
            const pool_tok = metal.AutoreleasePool.push();
            defer pool_tok.pop();

            const type_u32 = try arena.alloc(u32, N);
            for (type_idx, 0..) |ti, i| type_u32[i] = @intCast(ti);
            const recv_csr = try buildCsr(arena, N, nbr.receivers);
            const send_csr = try buildCsr(arena, N, nbr.senders);

            const b_senders = try ws.senders.uploadU32(mtl, nbr.senders);
            const b_receivers = try ws.receivers.uploadU32(mtl, nbr.receivers);
            const b_recv_ptr = try ws.recv_ptr.uploadU32(mtl, recv_csr.ptr);
            const b_recv_idx = try ws.recv_idx.uploadU32(mtl, recv_csr.idx);
            const b_send_ptr = try ws.send_ptr.uploadU32(mtl, send_csr.ptr);
            const b_send_idx = try ws.send_idx.uploadU32(mtl, send_csr.idx);
            const b_type = try ws.type_idx.uploadU32(mtl, type_u32);
            const b_sh = try ws.edge_sh.uploadF32(mtl, edge_sh);
            const b_rbf = try ws.edge_rbf.uploadF32(mtl, edge_rbf);

            var e_inter_gpu: f64 = 0.0;
            var ro1_pre_gpu: []f32 = &.{};
            var h_in_slices: [2][]f32 = undefined;
            var sc1_buf: []f32 = &.{};

            for (self.layers, 0..) |*layer, li| {
                const lws = &ws.layers[li];
                const b_h_in = try lws.h_in.uploadF32(mtl, h_cur);
                h_in_slices[li] = h_cur;
                const b_h_up = try lws.h_up.ensureF32(mtl, N * C);
                const b_tp_w = try lws.tp_w.ensureF32(mtl, E * 4 * C);
                const b_msg = try lws.msg_raw.ensureF32(mtl, N * 16 * C);
                const b_a = try lws.a_basis.ensureF32(mtl, N * 16 * C);
                const b_prod = try lws.prod_raw.ensureF32(mtl, N * C);
                const b_h_next = try lws.h_next.ensureF32(mtl, N * C);

                // Pre-size FCN scratch buffers before encoding
                for (layer.fcn, 0..) |*fl, fi| {
                    if (fi < layer.fcn.len - 1) {
                        _ = try lws.fcn_pa[fi].ensureF32(mtl, E * fl.out_dim);
                        _ = try lws.fcn_act[fi].ensureF32(mtl, E * fl.out_dim);
                    }
                }

                const cb = try mtl.commandBuffer();
                const enc = try cb.encoder();

                mtl.encodeGemm(enc, b_h_in, layer.linear_up.gpu_w.?, null, b_h_up, N, C, C, true, false);
                var cur_f = b_rbf;
                for (layer.fcn, 0..) |*fl, fi| {
                    const is_last = (fi == layer.fcn.len - 1);
                    if (!is_last) {
                        const b_pa = lws.fcn_pa[fi].buf.?;
                        const b_ac = lws.fcn_act[fi].buf.?;
                        mtl.encodeGemm(enc, cur_f, fl.gpu_w.?, null, b_pa, E, fl.out_dim, fl.in_dim, true, false);
                        mtl.encodeSiluScaledFwd(enc, b_pa, b_ac, E * fl.out_dim, self.act_scale);
                        cur_f = b_ac;
                    } else {
                        mtl.encodeGemm(enc, cur_f, fl.gpu_w.?, null, b_tp_w, E, fl.out_dim, fl.in_dim, true, false);
                    }
                }
                mtl.encodeMaceMsgFwd(enc, b_h_up, b_tp_w, b_sh, b_senders, b_recv_ptr, b_recv_idx, b_msg, N, E, C);
                mtl.encodeMaceLinSkipFwd(
                    enc,
                    b_msg,
                    layer.gpu_linear.?,
                    layer.gpu_skip_tp.?,
                    b_type,
                    b_a,
                    N,
                    self.n_elem,
                    C,
                    !layer.has_residual,
                    1.0 / layer.avg_num_neighbors,
                );
                mtl.encodeMaceSymFwd(
                    enc,
                    b_a,
                    b_type,
                    layer.gpu_w1.?,
                    layer.gpu_w2.?,
                    layer.gpu_w3.?,
                    layer.gpu_u1_idx.?,
                    layer.gpu_u1_val.?,
                    layer.gpu_u2_idx.?,
                    layer.gpu_u2_val.?,
                    layer.gpu_u3_idx.?,
                    layer.gpu_u3_val.?,
                    b_prod,
                    N,
                    C,
                    layer.uc1.len,
                    layer.uc2.len,
                    layer.uc3.len,
                );
                mtl.encodeGemm(enc, b_prod, layer.prod_linear.gpu_w.?, null, b_h_next, N, C, C, true, false);

                enc.end();
                cb.commit();
                try cb.wait();

                const h_next = try arena.alloc(f32, N * C);
                @memcpy(h_next, b_h_next.slice(f32)[0 .. N * C]);
                if (layer.has_residual) {
                    sc1_buf = try arena.alloc(f32, N * C);
                    for (0..N) |i| {
                        const w = layer.skip_tp[type_idx[i] * C * C ..][0 .. C * C];
                        const hi = h_in_slices[li][i * C ..][0..C];
                        for (0..C) |co| {
                            var s: f32 = 0.0;
                            const wr = w[co * C ..][0..C];
                            for (0..C) |ci| s = @mulAdd(f32, wr[ci], hi[ci], s);
                            sc1_buf[i * C + co] = s;
                            h_next[i * C + co] += s;
                        }
                    }
                }
                if (li == 0) {
                    for (0..N) |i| {
                        var s: f64 = 0.0;
                        const hi = h_next[i * C ..][0..C];
                        for (0..C) |c| s += @as(f64, hi[c]) * @as(f64, self.ro0_w[c]);
                        e_inter_gpu += s;
                    }
                } else {
                    const H = self.ro1_hidden;
                    ro1_pre_gpu = try arena.alloc(f32, N * H);
                    cpu.linear(self.pool, h_next, self.ro1_l1.data, null, ro1_pre_gpu, N, H, C, true, 0.0, false);
                    for (0..N) |i| {
                        var s: f64 = 0.0;
                        const rp = ro1_pre_gpu[i * H ..][0..H];
                        for (0..H) |h_i| s += @as(f64, silu(rp[h_i]) * self.act_scale) * @as(f64, self.ro1_l2[h_i]);
                        e_inter_gpu += s;
                    }
                }
                h_cur = h_next;
            }

            var forces_gpu: []f32 = &.{};
            if (need_vjp) {
                forces_gpu = try self.allocator.alloc(f32, N * 3);
                errdefer self.allocator.free(forces_gpu);
                @memset(forces_gpu, 0.0);

                const scale_f32: f32 = @floatCast(self.scale);
                const b_g_h_next = try ws.g_h_next.ensureF32(mtl, N * C);
                const b_g_h_in = try ws.g_h_in.ensureF32(mtl, N * C);
                const b_g_prod = try ws.g_prod.ensureF32(mtl, N * C);
                const b_g_a = try ws.g_a_basis.ensureF32(mtl, N * 16 * C);
                const b_g_msg = try ws.g_msg.ensureF32(mtl, N * 16 * C);
                const b_g_tp_w = try ws.g_tp_w.ensureF32(mtl, E * 4 * C);
                const b_g_h_up = try ws.g_h_up.ensureF32(mtl, N * C);
                const b_g_sh = try ws.g_edge_sh.ensureF32(mtl, E * 16);
                const b_g_rbf = try ws.g_edge_rbf.ensureF32(mtl, E * n_rbf);
                const b_g_rbf_tmp = try ws.g_rbf_tmp.ensureF32(mtl, E * n_rbf);
                var max_fcn_d: usize = n_rbf;
                for (self.layers) |*l| {
                    for (l.fcn) |*fl| max_fcn_d = @max(max_fcn_d, @max(fl.in_dim, fl.out_dim));
                }
                const b_fa = try ws.g_fcn_a.ensureF32(mtl, E * max_fcn_d);
                const b_fb = try ws.g_fcn_b.ensureF32(mtl, E * max_fcn_d);
                @memset(b_g_sh.slice(f32)[0 .. E * 16], 0.0);
                @memset(b_g_rbf.slice(f32)[0 .. E * n_rbf], 0.0);

                var g_h_cpu = try arena.alloc(f32, N * C);
                @memset(g_h_cpu, 0.0);

                var li: usize = n_inter;
                while (li > 0) {
                    li -= 1;
                    const layer = &self.layers[li];
                    const lws = &ws.layers[li];

                    if (li == 0) {
                        for (0..N) |i| {
                            for (0..C) |c| g_h_cpu[i * C + c] += self.ro0_w[c] * scale_f32;
                        }
                    } else {
                        const H = self.ro1_hidden;
                        const g_ro1_pre = try arena.alloc(f32, N * H);
                        for (0..N) |i| {
                            for (0..H) |h_i| g_ro1_pre[i * H + h_i] = siluBwd(ro1_pre_gpu[i * H + h_i], self.ro1_l2[h_i] * scale_f32) * self.act_scale;
                        }
                        const g_ro1_in = try arena.alloc(f32, N * C);
                        cpu.linear(self.pool, g_ro1_pre, self.ro1_l1.data, null, g_ro1_in, N, C, H, false, 0.0, false);
                        for (0..N * C) |j| g_h_cpu[j] += g_ro1_in[j];
                    }
                    @memcpy(b_g_h_next.slice(f32)[0 .. N * C], g_h_cpu);

                    const cb_b = try mtl.commandBuffer();
                    const enc_b = try cb_b.encoder();

                    mtl.encodeGemm(enc_b, b_g_h_next, layer.prod_linear.gpu_w.?, null, b_g_prod, N, C, C, false, false);
                    mtl.encodeMaceSymBwd(
                        enc_b,
                        lws.a_basis.buf.?,
                        b_g_prod,
                        b_type,
                        layer.gpu_w1.?,
                        layer.gpu_w2.?,
                        layer.gpu_w3.?,
                        layer.gpu_u1_idx.?,
                        layer.gpu_u1_val.?,
                        layer.gpu_u2_idx.?,
                        layer.gpu_u2_val.?,
                        layer.gpu_u3_idx.?,
                        layer.gpu_u3_val.?,
                        b_g_a,
                        N,
                        C,
                        layer.uc1.len,
                        layer.uc2.len,
                        layer.uc3.len,
                    );
                    mtl.encodeMaceLinSkipBwd(
                        enc_b,
                        b_g_a,
                        layer.gpu_linear.?,
                        layer.gpu_skip_tp.?,
                        b_type,
                        b_g_msg,
                        N,
                        self.n_elem,
                        C,
                        !layer.has_residual,
                        1.0 / layer.avg_num_neighbors,
                    );
                    mtl.encodeMaceMsgBwdEdge(enc_b, b_g_msg, lws.h_up.buf.?, lws.tp_w.buf.?, b_sh, b_senders, b_receivers, b_g_tp_w, b_g_sh, N, E, C);
                    mtl.encodeMaceMsgBwdNode(enc_b, b_g_msg, lws.tp_w.buf.?, b_sh, b_receivers, b_send_ptr, b_send_idx, b_g_h_up, N, E, C);
                    mtl.encodeGemm(enc_b, b_g_h_up, layer.linear_up.gpu_w.?, null, b_g_h_in, N, C, C, false, false);

                    // FCN backward on GPU
                    var cur_g = b_g_tp_w;
                    var ping: bool = false;
                    var fi: usize = layer.fcn.len;
                    while (fi > 0) {
                        fi -= 1;
                        const fl = &layer.fcn[fi];
                        const dst = if (fi == 0) b_g_rbf_tmp else (if (ping) b_fa else b_fb);
                        if (fi != 0) ping = !ping;
                        mtl.encodeGemm(enc_b, cur_g, fl.gpu_w.?, null, dst, E, fl.in_dim, fl.out_dim, false, false);
                        if (fi > 0) {
                            const g_pa = if (ping) b_fa else b_fb;
                            ping = !ping;
                            mtl.encodeSiluScaledBwd(enc_b, lws.fcn_pa[fi - 1].buf.?, dst, g_pa, E * fl.in_dim, self.act_scale);
                            cur_g = g_pa;
                        }
                    }
                    mtl.encodeAddVec(enc_b, b_g_rbf, b_g_rbf_tmp, b_g_rbf, E * n_rbf);
                    enc_b.end();
                    cb_b.commit();
                    try cb_b.wait();

                    if (li > 0) {
                        @memcpy(g_h_cpu, b_g_h_in.slice(f32)[0 .. N * C]);
                        if (layer.has_residual) {
                            for (0..N) |i| {
                                const w = layer.skip_tp[type_idx[i] * C * C ..][0 .. C * C];
                                const ghn = b_g_h_next.slice(f32)[i * C ..][0..C];
                                for (0..C) |co| {
                                    const go = ghn[co];
                                    const wr = w[co * C ..][0..C];
                                    for (0..C) |ci| g_h_cpu[i * C + ci] = @mulAdd(f32, wr[ci], go, g_h_cpu[i * C + ci]);
                                }
                            }
                        }
                    }
                }

                const g_edge_rbf_gpu = b_g_rbf.slice(f32)[0 .. E * n_rbf];
                const g_edge_sh_gpu = b_g_sh.slice(f32)[0 .. E * 16];
                for (0..E) |e| {
                    const d = nbr.distances[e];
                    if (d <= 1.0e-12) continue;
                    const inv_d = 1.0 / d;
                    const inv_d2 = inv_d * inv_d;
                    const ux = edge_u[e * 3 + 0];
                    const uy = edge_u[e * 3 + 1];
                    const uz = edge_u[e * 3 + 2];
                    const ce = edge_env[e];

                    var d_dist: f32 = 0.0;
                    var d_env_e: f32 = 0.0;
                    for (0..n_rbf) |k| {
                        const gr = g_edge_rbf_gpu[e * n_rbf + k];
                        const bv = edge_bessel[e * n_rbf + k];
                        d_env_e += gr * bv;
                        const wk = self.bessel_weights[k];
                        const dbv_dd = self.bessel_prefactor * (wk * @cos(wk * d) * inv_d - @sin(wk * d) * inv_d2);
                        d_dist += gr * ce * dbv_dd;
                    }
                    d_dist += d_env_e * edge_denv[e];

                    var g_sh_loc: [16]f32 = undefined;
                    @memcpy(&g_sh_loc, g_edge_sh_gpu[e * 16 ..][0..16]);
                    const d_u = e3nnShL3Bwd(ux, uy, uz, &g_sh_loc);
                    const dot_du_u = d_u[0] * ux + d_u[1] * uy + d_u[2] * uz;
                    const dvx = (d_u[0] - dot_du_u * ux) * inv_d + d_dist * ux;
                    const dvy = (d_u[1] - dot_du_u * uy) * inv_d + d_dist * uy;
                    const dvz = (d_u[2] - dot_du_u * uz) * inv_d + d_dist * uz;

                    const s = nbr.senders[e];
                    const t = nbr.receivers[e];
                    forces_gpu[s * 3 + 0] += dvx;
                    forces_gpu[s * 3 + 1] += dvy;
                    forces_gpu[s * 3 + 2] += dvz;
                    forces_gpu[t * 3 + 0] -= dvx;
                    forces_gpu[t * 3 + 1] -= dvy;
                    forces_gpu[t * 3 + 2] -= dvz;
                }
            }

            const e_inter_scaled_gpu: f64 = e_inter_gpu * self.scale + self.shift * @as(f64, @floatFromInt(N));
            const t1_gpu = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();
            return .{
                .allocator = self.allocator,
                .energy_ev = e_inter_scaled_gpu + e_ref,
                .interaction_energy_ev = e_inter_scaled_gpu,
                .reference_energy_ev = e_ref,
                .zbl_energy_ev = 0.0,
                .forces = forces_gpu,
                .confidence = &.{},
                .n_edges = E,
                .elapsed_ms = @as(f64, @floatFromInt(t1_gpu - t0)) / 1.0e6,
            };
        }

        // 3. Interaction + Product + Readout blocks (CPU fallback)
        const tapes = try arena.alloc(LayerTape, n_inter);
        var e_inter_sum: f64 = 0.0;
        var ro1_pre: []f32 = &.{};
        var ro1_h_in: []f32 = &.{};

        for (self.layers, 0..) |*layer, li| {
            const h_in = h_cur;
            const h_up = try arena.alloc(f32, N * C);
            cpu.linear(self.pool, h_in, layer.linear_up.data, null, h_up, N, C, C, true, 0.0, false);

            // Residual skip_tp for layer 1
            const sc: ?[]f32 = if (layer.has_residual) blk: {
                const sb = try arena.alloc(f32, N * C);
                for (0..N) |i| {
                    const w = layer.skip_tp[type_idx[i] * C * C ..][0 .. C * C];
                    const hi = h_in[i * C ..][0..C];
                    const dst = sb[i * C ..][0..C];
                    for (0..C) |co| {
                        var s: f32 = 0.0;
                        const wr = w[co * C ..][0..C];
                        for (0..C) |ci| s = @mulAdd(f32, wr[ci], hi[ci], s);
                        dst[co] = s;
                    }
                }
                break :blk sb;
            } else null;

            // FCN radial weights [E, 4*C] (already folded with conv_tp path_weight!)
            const tp_w = try arena.alloc(f32, E * 4 * C);
            const fcn_tape = if (E > 0)
                try self.runFcnFwd(arena, layer.fcn, edge_rbf, E, tp_w, need_vjp)
            else
                FcnTape{ .inputs = &.{}, .pre_acts = &.{} };

            // Message passing: mji[e, l, m, c] = h_up[s, c] * tp_w[e, l, c] * Y[e, l, m] -> sum over e into receiver t!
            // Store msg_raw in [N, 16, C] (index (i * 16 + m_flat) * C + c)
            const msg_raw = try arena.alloc(f32, N * 16 * C);
            @memset(msg_raw, 0.0);
            for (0..E) |e| {
                const s = nbr.senders[e];
                const t = nbr.receivers[e];
                const hs = h_up[s * C ..][0..C];
                const tw = tp_w[e * 4 * C ..];
                const sh = edge_sh[e * 16 ..];
                for (0..4) |l_deg| {
                    const off = l_offsets[l_deg];
                    const cnt = l_counts[l_deg];
                    const tw_l = tw[l_deg * C ..][0..C];
                    for (0..cnt) |mi| {
                        const mf = off + mi;
                        const yv = sh[mf];
                        const dst = msg_raw[(t * 16 + mf) * C ..][0..C];
                        for (0..C) |c| {
                            dst[c] = @mulAdd(f32, hs[c] * tw_l[c], yv, dst[c]);
                        }
                    }
                }
            }

            // Linear (block-diag per l) / avg_num_neighbors + layer-0 skip_tp -> A basis [N, 16, C]
            const inv_avg = 1.0 / layer.avg_num_neighbors;
            const a_basis = try arena.alloc(f32, N * 16 * C);
            const msg_lin = try arena.alloc(f32, N * 16 * C);
            for (0..N) |i| {
                const z = type_idx[i];
                for (0..4) |l_deg| {
                    const off = l_offsets[l_deg];
                    const cnt = l_counts[l_deg];
                    const lw = layer.linear[l_deg * C * C ..][0 .. C * C];
                    const sw = if (!layer.has_residual) layer.skip_tp[(l_deg * self.n_elem + z) * C * C ..][0 .. C * C] else undefined;
                    for (0..cnt) |mi| {
                        const mf = off + mi;
                        const src = msg_raw[(i * 16 + mf) * C ..][0..C];
                        const mid = msg_lin[(i * 16 + mf) * C ..][0..C];
                        for (0..C) |co| {
                            var s: f32 = 0.0;
                            const wr = lw[co * C ..][0..C];
                            for (0..C) |ci| s = @mulAdd(f32, wr[ci], src[ci], s);
                            mid[co] = s * inv_avg;
                        }
                        const dst = a_basis[(i * 16 + mf) * C ..][0..C];
                        if (!layer.has_residual) {
                            for (0..C) |co| {
                                var s: f32 = 0.0;
                                const wr = sw[co * C ..][0..C];
                                for (0..C) |ci| s = @mulAdd(f32, wr[ci], mid[ci], s);
                                dst[co] = s;
                            }
                        } else {
                            @memcpy(dst, mid);
                        }
                    }
                }
            }

            // Symmetric contraction (sparse U1, U2, U3) -> prod_raw [N, C]
            const prod_raw = try arena.alloc(f32, N * C);
            @memset(prod_raw, 0.0);
            for (0..N) |i| {
                const z = type_idx[i];
                const ab = a_basis[i * 16 * C ..];
                const dst = prod_raw[i * C ..][0..C];
                const w1z = layer.w1[z * 1 * C ..];
                const w2z = layer.w2[z * 4 * C ..];
                const w3z = layer.w3[z * 23 * C ..];

                for (layer.uc1) |u| {
                    const m1 = ab[@as(usize, u.m1) * C ..][0..C];
                    const w = w1z[@as(usize, u.k) * C ..][0..C];
                    for (0..C) |c| dst[c] = @mulAdd(f32, u.val * w[c], m1[c], dst[c]);
                }
                for (layer.uc2) |u| {
                    const m1 = ab[@as(usize, u.m1) * C ..][0..C];
                    const m2 = ab[@as(usize, u.m2) * C ..][0..C];
                    const w = w2z[@as(usize, u.k) * C ..][0..C];
                    for (0..C) |c| dst[c] = @mulAdd(f32, u.val * w[c] * m1[c], m2[c], dst[c]);
                }
                for (layer.uc3) |u| {
                    const m1 = ab[@as(usize, u.m1) * C ..][0..C];
                    const m2 = ab[@as(usize, u.m2) * C ..][0..C];
                    const m3 = ab[@as(usize, u.m3) * C ..][0..C];
                    const w = w3z[@as(usize, u.k) * C ..][0..C];
                    for (0..C) |c| dst[c] = @mulAdd(f32, u.val * w[c] * m1[c] * m2[c], m3[c], dst[c]);
                }
            }

            // Product linear (+ optional residual sc)
            const h_next = try arena.alloc(f32, N * C);
            cpu.linear(self.pool, prod_raw, layer.prod_linear.data, null, h_next, N, C, C, true, 0.0, false);
            if (sc) |svec| {
                for (0..N * C) |j| h_next[j] += svec[j];
            }

            tapes[li] = .{
                .h_in = h_in,
                .h_up = h_up,
                .tp_w = tp_w,
                .fcn_tape = fcn_tape,
                .msg_raw = msg_raw,
                .a_basis = a_basis,
                .sc = sc,
                .prod_raw = prod_raw,
            };

            // Readout
            if (li == 0) {
                for (0..N) |i| {
                    var s: f64 = 0.0;
                    const hi = h_next[i * C ..][0..C];
                    for (0..C) |c| s += @as(f64, hi[c]) * @as(f64, self.ro0_w[c]);
                    e_inter_sum += s;
                }
            } else {
                const H = self.ro1_hidden;
                ro1_h_in = h_next;
                ro1_pre = try arena.alloc(f32, N * H);
                cpu.linear(self.pool, h_next, self.ro1_l1.data, null, ro1_pre, N, H, C, true, 0.0, false);
                for (0..N) |i| {
                    var s: f64 = 0.0;
                    const rp = ro1_pre[i * H ..][0..H];
                    for (0..H) |h_i| s += @as(f64, silu(rp[h_i]) * self.act_scale) * @as(f64, self.ro1_l2[h_i]);
                    e_inter_sum += s;
                }
            }
            h_cur = h_next;
        }

        const e_inter_scaled: f64 = e_inter_sum * self.scale + self.shift * @as(f64, @floatFromInt(N));

        // 4. Reverse-mode VJP for analytical forces
        var forces_out: []f32 = &.{};
        if (need_vjp) {
            forces_out = try self.allocator.alloc(f32, N * 3);
            errdefer self.allocator.free(forces_out);
            @memset(forces_out, 0.0);

            if (E > 0) {
                const scale_f32: f32 = @floatCast(self.scale);
                const g_edge_sh = try arena.alloc(f32, E * 16);
                @memset(g_edge_sh, 0.0);
                const g_edge_rbf = try arena.alloc(f32, E * n_rbf);
                @memset(g_edge_rbf, 0.0);

                var g_h_next = try arena.alloc(f32, N * C);
                @memset(g_h_next, 0.0);

                var li: usize = n_inter;
                while (li > 0) {
                    li -= 1;
                    const layer = &self.layers[li];
                    const lt = &tapes[li];

                    // Add readout gradient into g_h_next
                    if (li == 0) {
                        for (0..N) |i| {
                            const ghn = g_h_next[i * C ..][0..C];
                            for (0..C) |c| ghn[c] += self.ro0_w[c] * scale_f32;
                        }
                    } else {
                        const H = self.ro1_hidden;
                        const g_ro1_pre = try arena.alloc(f32, N * H);
                        for (0..N) |i| {
                            const rp = ro1_pre[i * H ..][0..H];
                            const grp = g_ro1_pre[i * H ..][0..H];
                            for (0..H) |h_i| grp[h_i] = siluBwd(rp[h_i], self.ro1_l2[h_i] * scale_f32) * self.act_scale;
                        }
                        const g_ro1_in = try arena.alloc(f32, N * C);
                        cpu.linear(self.pool, g_ro1_pre, self.ro1_l1.data, null, g_ro1_in, N, C, H, false, 0.0, false);
                        for (0..N * C) |j| g_h_next[j] += g_ro1_in[j];
                    }

                    // Backprop prod_linear (+ residual sc)
                    const g_prod_raw = try arena.alloc(f32, N * C);
                    cpu.linear(self.pool, g_h_next, layer.prod_linear.data, null, g_prod_raw, N, C, C, false, 0.0, false);

                    const g_h_in = try arena.alloc(f32, N * C);
                    @memset(g_h_in, 0.0);
                    if (layer.has_residual) {
                        for (0..N) |i| {
                            const w = layer.skip_tp[type_idx[i] * C * C ..][0 .. C * C];
                            const ghn = g_h_next[i * C ..][0..C];
                            const ghi = g_h_in[i * C ..][0..C];
                            for (0..C) |co| {
                                const go = ghn[co];
                                const wr = w[co * C ..][0..C];
                                for (0..C) |ci| ghi[ci] = @mulAdd(f32, wr[ci], go, ghi[ci]);
                            }
                        }
                    }

                    // Backprop symmetric contraction -> g_a_basis [N, 16, C]
                    const g_a_basis = try arena.alloc(f32, N * 16 * C);
                    @memset(g_a_basis, 0.0);
                    for (0..N) |i| {
                        const z = type_idx[i];
                        const ab = lt.a_basis[i * 16 * C ..];
                        const gab = g_a_basis[i * 16 * C ..];
                        const gp = g_prod_raw[i * C ..][0..C];
                        const w1z = layer.w1[z * 1 * C ..];
                        const w2z = layer.w2[z * 4 * C ..];
                        const w3z = layer.w3[z * 23 * C ..];

                        for (layer.uc1) |u| {
                            const gm1 = gab[@as(usize, u.m1) * C ..][0..C];
                            const w = w1z[@as(usize, u.k) * C ..][0..C];
                            for (0..C) |c| gm1[c] = @mulAdd(f32, u.val * w[c], gp[c], gm1[c]);
                        }
                        for (layer.uc2) |u| {
                            const m1 = ab[@as(usize, u.m1) * C ..][0..C];
                            const m2 = ab[@as(usize, u.m2) * C ..][0..C];
                            const gm1 = gab[@as(usize, u.m1) * C ..][0..C];
                            const gm2 = gab[@as(usize, u.m2) * C ..][0..C];
                            const w = w2z[@as(usize, u.k) * C ..][0..C];
                            for (0..C) |c| {
                                const gw = u.val * w[c] * gp[c];
                                gm1[c] = @mulAdd(f32, gw, m2[c], gm1[c]);
                                gm2[c] = @mulAdd(f32, gw, m1[c], gm2[c]);
                            }
                        }
                        for (layer.uc3) |u| {
                            const m1 = ab[@as(usize, u.m1) * C ..][0..C];
                            const m2 = ab[@as(usize, u.m2) * C ..][0..C];
                            const m3 = ab[@as(usize, u.m3) * C ..][0..C];
                            const gm1 = gab[@as(usize, u.m1) * C ..][0..C];
                            const gm2 = gab[@as(usize, u.m2) * C ..][0..C];
                            const gm3 = gab[@as(usize, u.m3) * C ..][0..C];
                            const w = w3z[@as(usize, u.k) * C ..][0..C];
                            for (0..C) |c| {
                                const gw = u.val * w[c] * gp[c];
                                gm1[c] = @mulAdd(f32, gw, m2[c] * m3[c], gm1[c]);
                                gm2[c] = @mulAdd(f32, gw, m1[c] * m3[c], gm2[c]);
                                gm3[c] = @mulAdd(f32, gw, m1[c] * m2[c], gm3[c]);
                            }
                        }
                    }

                    // Backprop layer-0 skip_tp + linear / avg_num_neighbors -> g_msg_raw [N, 16, C]
                    const inv_avg = 1.0 / layer.avg_num_neighbors;
                    const g_msg_raw = try arena.alloc(f32, N * 16 * C);
                    @memset(g_msg_raw, 0.0);
                    var g_mid_buf = try arena.alloc(f32, C);
                    for (0..N) |i| {
                        const z = type_idx[i];
                        for (0..4) |l_deg| {
                            const off = l_offsets[l_deg];
                            const cnt = l_counts[l_deg];
                            const lw = layer.linear[l_deg * C * C ..][0 .. C * C];
                            const sw = if (!layer.has_residual) layer.skip_tp[(l_deg * self.n_elem + z) * C * C ..][0 .. C * C] else undefined;
                            for (0..cnt) |mi| {
                                const mf = off + mi;
                                const gab = g_a_basis[(i * 16 + mf) * C ..][0..C];
                                const gmid: []const f32 = if (!layer.has_residual) blk: {
                                    @memset(g_mid_buf, 0.0);
                                    for (0..C) |co| {
                                        const go = gab[co];
                                        const wr = sw[co * C ..][0..C];
                                        for (0..C) |ci| g_mid_buf[ci] = @mulAdd(f32, wr[ci], go, g_mid_buf[ci]);
                                    }
                                    break :blk g_mid_buf;
                                } else gab;
                                const gmr = g_msg_raw[(i * 16 + mf) * C ..][0..C];
                                for (0..C) |co| {
                                    const go = gmid[co] * inv_avg;
                                    const wr = lw[co * C ..][0..C];
                                    for (0..C) |ci| gmr[ci] = @mulAdd(f32, wr[ci], go, gmr[ci]);
                                }
                            }
                        }
                    }

                    // Backprop message passing -> g_h_up, g_tp_w, g_edge_sh
                    const g_h_up = try arena.alloc(f32, N * C);
                    @memset(g_h_up, 0.0);
                    const g_tp_w = try arena.alloc(f32, E * 4 * C);
                    @memset(g_tp_w, 0.0);

                    for (0..E) |e| {
                        const s = nbr.senders[e];
                        const t = nbr.receivers[e];
                        const hs = lt.h_up[s * C ..][0..C];
                        const ghs = g_h_up[s * C ..][0..C];
                        const tw = lt.tp_w[e * 4 * C ..];
                        const gtw = g_tp_w[e * 4 * C ..];
                        const sh = edge_sh[e * 16 ..];
                        const gsh = g_edge_sh[e * 16 ..];
                        for (0..4) |l_deg| {
                            const off = l_offsets[l_deg];
                            const cnt = l_counts[l_deg];
                            const tw_l = tw[l_deg * C ..][0..C];
                            const gtw_l = gtw[l_deg * C ..][0..C];
                            for (0..cnt) |mi| {
                                const mf = off + mi;
                                const yv = sh[mf];
                                const gmr = g_msg_raw[(t * 16 + mf) * C ..][0..C];
                                var gy_acc: f32 = 0.0;
                                for (0..C) |c| {
                                    const gm = gmr[c];
                                    const hw = hs[c] * tw_l[c];
                                    gy_acc = @mulAdd(f32, gm, hw, gy_acc);
                                    const gmy = gm * yv;
                                    ghs[c] = @mulAdd(f32, gmy, tw_l[c], ghs[c]);
                                    gtw_l[c] = @mulAdd(f32, gmy, hs[c], gtw_l[c]);
                                }
                                gsh[mf] += gy_acc;
                            }
                        }
                    }

                    // Backprop FCN -> g_edge_rbf
                    const g_rbf_l = try arena.alloc(f32, E * n_rbf);
                    try self.runFcnBwd(arena, layer.fcn, &lt.fcn_tape, g_tp_w, g_rbf_l, E);
                    for (0..E * n_rbf) |j| g_edge_rbf[j] += g_rbf_l[j];

                    // Backprop linear_up -> g_h_in
                    const g_hu_in = try arena.alloc(f32, N * C);
                    cpu.linear(self.pool, g_h_up, layer.linear_up.data, null, g_hu_in, N, C, C, false, 0.0, false);
                    for (0..N * C) |j| g_h_in[j] += g_hu_in[j];

                    g_h_next = g_h_in;
                }

                // Backprop edge_sh & edge_rbf -> vectors -> coords
                // F[s] += dE/dv, F[t] -= dE/dv since v = r[t] - r[s]
                for (0..E) |e| {
                    const d = nbr.distances[e];
                    if (d <= 1.0e-12) continue;
                    const inv_d = 1.0 / d;
                    const inv_d2 = inv_d * inv_d;
                    const ux = edge_u[e * 3 + 0];
                    const uy = edge_u[e * 3 + 1];
                    const uz = edge_u[e * 3 + 2];
                    const ce = edge_env[e];

                    var d_dist: f32 = 0.0;
                    var d_env_e: f32 = 0.0;
                    for (0..n_rbf) |k| {
                        const gr = g_edge_rbf[e * n_rbf + k];
                        const bv = edge_bessel[e * n_rbf + k];
                        d_env_e += gr * bv;
                        const wk = self.bessel_weights[k];
                        const dbv_dd = self.bessel_prefactor * (wk * @cos(wk * d) * inv_d - @sin(wk * d) * inv_d2);
                        d_dist += gr * ce * dbv_dd;
                    }
                    d_dist += d_env_e * edge_denv[e];

                    var g_sh_loc: [16]f32 = undefined;
                    @memcpy(&g_sh_loc, g_edge_sh[e * 16 ..][0..16]);
                    const d_u = e3nnShL3Bwd(ux, uy, uz, &g_sh_loc);
                    const dot_du_u = d_u[0] * ux + d_u[1] * uy + d_u[2] * uz;
                    const dvx = (d_u[0] - dot_du_u * ux) * inv_d + d_dist * ux;
                    const dvy = (d_u[1] - dot_du_u * uy) * inv_d + d_dist * uy;
                    const dvz = (d_u[2] - dot_du_u * uz) * inv_d + d_dist * uz;

                    const s = nbr.senders[e];
                    const t = nbr.receivers[e];
                    forces_out[s * 3 + 0] += dvx;
                    forces_out[s * 3 + 1] += dvy;
                    forces_out[s * 3 + 2] += dvz;
                    forces_out[t * 3 + 0] -= dvx;
                    forces_out[t * 3 + 1] -= dvy;
                    forces_out[t * 3 + 2] -= dvz;
                }
            }
        }

        const t1 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();
        return .{
            .allocator = self.allocator,
            .energy_ev = e_inter_scaled + e_ref,
            .interaction_energy_ev = e_inter_scaled,
            .reference_energy_ev = e_ref,
            .zbl_energy_ev = 0.0,
            .forces = forces_out,
            .confidence = &.{},
            .n_edges = E,
            .elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1.0e6,
        };
    }
};

fn allocLayers(
    allocator: Allocator,
    store: *const st.Store,
    gpu: ?*const metal.Engine,
    n_inter: usize,
    fcn_layers: usize,
    avg_arr: []const f32,
) ![]InteractionLayer {
    const layers = try allocator.alloc(InteractionLayer, n_inter);
    errdefer allocator.free(layers);
    var loaded: usize = 0;
    errdefer for (layers[0..loaded]) |*l| l.deinit(allocator);
    for (0..n_inter) |i| {
        layers[i] = try InteractionLayer.load(allocator, store, gpu, i, fcn_layers, avg_arr[i]);
        loaded += 1;
    }
    return layers;
}

fn parseMetaF32(store: *const st.Store, key: []const u8, fallback: f32) f32 {
    const s = store.getMeta(key) orelse return fallback;
    return std.fmt.parseFloat(f32, s) catch fallback;
}

fn parseMetaF64(store: *const st.Store, key: []const u8, fallback: f64) f64 {
    const s = store.getMeta(key) orelse return fallback;
    return std.fmt.parseFloat(f64, s) catch fallback;
}

fn parseMetaUsize(store: *const st.Store, key: []const u8, fallback: usize) usize {
    const s = store.getMeta(key) orelse return fallback;
    return std.fmt.parseInt(usize, s, 10) catch fallback;
}
