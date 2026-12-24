//! Pure-Zig `orb-v3` (`Orb-Mol`) Machine Learning Interatomic Potential engine.
//!
//! Supports BOTH:
//!   - `orb-v3-direct-omol`: forward-only energy + direct ForceHead (with net force
//!     & non-PBC net torque removal + ZBL sum-aggregated energy & forces).
//!   - `orb-v3-conservative-omol`: scalar energy + exact analytical reverse-mode VJP
//!     forces `F = -∂E/∂r` backpropagating through EnergyHead -> 5 AttentionInteractionNetwork
//!     layers -> Edge Encoder -> RBF / Spherical Harmonics / Cutoff -> atomic positions
//!     (+ ZBL mean-aggregated energy & conservative forces matching upstream `pretrained.py`).
//!
//! Dual compute backend:
//!   - Apple Metal GPU (`--gpu`, default on macOS aarch64) via unified-memory FP32 tiled GEMM.
//!   - Multi-threaded SIMD CPU (`--cpu`) with macOS Accelerate AMX (`cblas_sgemm`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const graph_mod = @import("graph.zig");
const om = @import("orb_math.zig");
const cpu = @import("cpu_backend.zig");
const metal = @import("metal_backend.zig");

pub const ev_to_kcal_mol: f64 = 23.060548;

pub const Backend = enum {
    auto,
    gpu,
    cpu,
};

pub const ModelType = enum {
    direct,
    conservative,
};

pub const EvalOptions = struct {
    total_charge: f32 = 0.0,
    spin_multiplicity: f32 = 1.0,
    compute_forces: bool = true,
    compute_confidence: bool = false,
    pbc: [3]bool = .{ false, false, false },
    cell: [9]f64 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};

pub const EvalResult = struct {
    allocator: Allocator,
    /// Total absolute energy in eV (`f64` for sub-meV precision over ~1e4-1e5 eV reference offsets).
    energy_ev: f64,
    /// Interaction energy (without atomic reference energy) in eV.
    interaction_energy_ev: f64,
    /// Atomic reference energy sum in eV.
    reference_energy_ev: f64,
    /// ZBL pair repulsion contribution in eV (already included in `energy_ev` and `interaction_energy_ev`).
    zbl_energy_ev: f64,
    /// Per-atom forces in eV/Å (`[n_atoms * 3]`), or empty if `compute_forces = false`.
    forces: []f32,
    /// Optional per-atom mean force-error confidence expectation in eV/Å (`[n_atoms]`).
    confidence: []f32,
    n_edges: usize,
    elapsed_ms: f64,

    pub fn deinit(self: *EvalResult) void {
        if (self.forces.len > 0) self.allocator.free(self.forces);
        if (self.confidence.len > 0) self.allocator.free(self.confidence);
        self.* = undefined;
    }

    pub fn fmax(self: *const EvalResult) f32 {
        var mx: f32 = 0.0;
        const n = self.forces.len / 3;
        for (0..n) |i| {
            const fx = self.forces[i * 3 + 0];
            const fy = self.forces[i * 3 + 1];
            const fz = self.forces[i * 3 + 2];
            const mag = @sqrt(fx * fx + fy * fy + fz * fz);
            if (mag > mx) mx = mag;
        }
        return mx;
    }
};

pub const Config = struct {
    model_type: ModelType,
    latent_dim: usize,
    num_elements: usize,
    num_layers: usize,
    base_mlp_hidden_dim: usize,
    base_mlp_depth: usize,
    head_mlp_hidden_dim: usize,
    head_mlp_depth: usize,
    radius: f64,
    max_num_neighbors: usize,
    num_bases: usize,
    lmax: usize,
    rms_norm_eps: f32,
    has_charge_spin_cond: bool,
    has_forces_head: bool,
    has_confidence_head: bool,
    confidence_num_bins: usize,
    force_remove_mean: bool,
    force_remove_torque_nonpbc: bool,
    zbl_enabled: bool,
    zbl_p: f32,
    zbl_a_exp: f32,
    zbl_a_prefactor: f32,
    zbl_mean_aggregate: bool,
    zbl_z_index_offset: u8,
    energy_norm_mean: f32,
    energy_norm_std: f32,
    force_norm_mean: f32,
    force_norm_std: f32,
};

const LinearWeights = struct {
    in_dim: usize,
    out_dim: usize,
    weight: []f32, // [out_dim, in_dim]
    bias: []f32, // [out_dim]
    gpu_w: ?metal.Buffer = null,
    gpu_b: ?metal.Buffer = null,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, w_name: []const u8, b_name: []const u8) !LinearWeights {
        const wi = store.get(w_name) orelse return error.MissingTensor;
        if (wi.ndim != 2) return error.ShapeMismatch;
        const out_dim = wi.shape[0];
        const in_dim = wi.shape[1];
        const weight = try store.loadF32Alloc(alloc, w_name);
        errdefer alloc.free(weight);
        const bias = try store.loadF32Alloc(alloc, b_name);
        errdefer alloc.free(bias);

        var lw: LinearWeights = .{
            .in_dim = in_dim,
            .out_dim = out_dim,
            .weight = weight,
            .bias = bias,
        };
        if (gpu) |g| {
            lw.gpu_w = try g.bufferFromSlice(weight);
            lw.gpu_b = try g.bufferFromSlice(bias);
        }
        return lw;
    }

    fn deinit(self: *LinearWeights, alloc: Allocator) void {
        if (self.gpu_w) |b| b.deinit();
        if (self.gpu_b) |b| b.deinit();
        alloc.free(self.weight);
        alloc.free(self.bias);
        self.* = undefined;
    }
};

const Mlp = struct {
    layers: []LinearWeights,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, prefix: []const u8, n_layers: usize) !Mlp {
        const layers = try alloc.alloc(LinearWeights, n_layers);
        errdefer alloc.free(layers);
        var loaded: usize = 0;
        errdefer {
            for (layers[0..loaded]) |*l| l.deinit(alloc);
        }
        var wn_buf: [160]u8 = undefined;
        var bn_buf: [160]u8 = undefined;
        for (0..n_layers) |i| {
            const wn = try std.fmt.bufPrint(&wn_buf, "{s}.NN-{d}.weight", .{ prefix, i });
            const bn = try std.fmt.bufPrint(&bn_buf, "{s}.NN-{d}.bias", .{ prefix, i });
            layers[i] = try LinearWeights.load(alloc, store, gpu, wn, bn);
            loaded += 1;
        }
        return .{ .layers = layers };
    }

    fn deinit(self: *Mlp, alloc: Allocator) void {
        for (self.layers) |*l| l.deinit(alloc);
        alloc.free(self.layers);
        self.* = undefined;
    }
};

const NormedMlp = struct {
    mlp: Mlp,
    norm_w: []f32,
    gpu_norm_w: ?metal.Buffer = null,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, prefix: []const u8, n_layers: usize) !NormedMlp {
        var mb: [160]u8 = undefined;
        var nb: [160]u8 = undefined;
        const m_pref = try std.fmt.bufPrint(&mb, "{s}.mlp", .{prefix});
        const n_name = try std.fmt.bufPrint(&nb, "{s}.layer_norm.weight", .{prefix});
        var mlp = try Mlp.load(alloc, store, gpu, m_pref, n_layers);
        errdefer mlp.deinit(alloc);
        const norm_w = try store.loadF32Alloc(alloc, n_name);
        errdefer alloc.free(norm_w);
        return .{
            .mlp = mlp,
            .norm_w = norm_w,
            .gpu_norm_w = if (gpu) |g| try g.bufferFromSlice(norm_w) else null,
        };
    }

    fn deinit(self: *NormedMlp, alloc: Allocator) void {
        if (self.gpu_norm_w) |b| b.deinit();
        alloc.free(self.norm_w);
        self.mlp.deinit(alloc);
        self.* = undefined;
    }
};

const InteractionLayer = struct {
    node_mlp: NormedMlp,
    edge_mlp: NormedMlp,
    recv_attn: LinearWeights,
    send_attn: LinearWeights,
    cond_node_proj: ?LinearWeights,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, idx: usize, n_layers: usize, has_cond: bool) !InteractionLayer {
        var buf: [160]u8 = undefined;
        var node_mlp = try NormedMlp.load(alloc, store, gpu, try std.fmt.bufPrint(&buf, "model.gnn_stacks.{d}._node_mlp", .{idx}), n_layers);
        errdefer node_mlp.deinit(alloc);
        var edge_mlp = try NormedMlp.load(alloc, store, gpu, try std.fmt.bufPrint(&buf, "model.gnn_stacks.{d}._edge_mlp", .{idx}), n_layers);
        errdefer edge_mlp.deinit(alloc);

        var wb: [160]u8 = undefined;
        var bb: [160]u8 = undefined;
        var recv_attn = try LinearWeights.load(
            alloc,
            store,
            gpu,
            try std.fmt.bufPrint(&wb, "model.gnn_stacks.{d}._receive_attn.weight", .{idx}),
            try std.fmt.bufPrint(&bb, "model.gnn_stacks.{d}._receive_attn.bias", .{idx}),
        );
        errdefer recv_attn.deinit(alloc);
        var send_attn = try LinearWeights.load(
            alloc,
            store,
            gpu,
            try std.fmt.bufPrint(&wb, "model.gnn_stacks.{d}._send_attn.weight", .{idx}),
            try std.fmt.bufPrint(&bb, "model.gnn_stacks.{d}._send_attn.bias", .{idx}),
        );
        errdefer send_attn.deinit(alloc);

        const cond_proj: ?LinearWeights = if (has_cond)
            try LinearWeights.load(
                alloc,
                store,
                gpu,
                try std.fmt.bufPrint(&wb, "model.gnn_stacks.{d}._cond_node_proj.weight", .{idx}),
                try std.fmt.bufPrint(&bb, "model.gnn_stacks.{d}._cond_node_proj.bias", .{idx}),
            )
        else
            null;

        return .{
            .node_mlp = node_mlp,
            .edge_mlp = edge_mlp,
            .recv_attn = recv_attn,
            .send_attn = send_attn,
            .cond_node_proj = cond_proj,
        };
    }

    fn deinit(self: *InteractionLayer, alloc: Allocator) void {
        if (self.cond_node_proj) |*c| c.deinit(alloc);
        self.send_attn.deinit(alloc);
        self.recv_attn.deinit(alloc);
        self.edge_mlp.deinit(alloc);
        self.node_mlp.deinit(alloc);
        self.* = undefined;
    }
};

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

fn parseMetaBool(store: *const st.Store, key: []const u8, fallback: bool) bool {
    const s = store.getMeta(key) orelse return fallback;
    if (std.mem.eql(u8, s, "true")) return true;
    if (std.mem.eql(u8, s, "false")) return false;
    return fallback;
}

const MlpTape = struct {
    // Saved pre-activation inputs for layers 0..n_layers-1 (h_0..h_{L-2}) plus pre-norm output
    inputs: [][]f32, // len = n_layers (inputs[0] is borrowed from caller!)
    pre_acts: [][]f32, // len = n_layers - 1 (pre-SiLU values for hidden layers)
    pre_norm: []f32,
    inv_rms: []f32,
};

const LayerTape = struct {
    edge_cat: []f32, // [E, 3D]
    node_cat: []f32, // [N, 3D]
    edge_upd: []f32, // [E, D]
    recv_sig: []f32, // [E]
    send_sig: []f32, // [E]
    recv_attn: []f32, // [E]
    send_attn: []f32, // [E]
    edge_mlp: MlpTape,
    node_mlp: MlpTape,
};

const GpuMlpTape = struct {
    pre_acts: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    acts: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    pre_norm: metal.ScratchBuf = .{},
    inv_rms: metal.ScratchBuf = .{},

    fn deinit(self: *GpuMlpTape) void {
        for (&self.pre_acts) |*b| b.deinit();
        for (&self.acts) |*b| b.deinit();
        self.pre_norm.deinit();
        self.inv_rms.deinit();
    }
};

const GpuLayerTape = struct {
    cond_bias: metal.ScratchBuf = .{},
    edge_cat: metal.ScratchBuf = .{},
    node_cat: metal.ScratchBuf = .{},
    edge_upd: metal.ScratchBuf = .{},
    r_sig: metal.ScratchBuf = .{},
    s_sig: metal.ScratchBuf = .{},
    r_attn: metal.ScratchBuf = .{},
    s_attn: metal.ScratchBuf = .{},
    edge_mlp: GpuMlpTape = .{},
    node_mlp: GpuMlpTape = .{},

    fn deinit(self: *GpuLayerTape) void {
        self.cond_bias.deinit();
        self.edge_cat.deinit();
        self.node_cat.deinit();
        self.edge_upd.deinit();
        self.r_sig.deinit();
        self.s_sig.deinit();
        self.r_attn.deinit();
        self.s_attn.deinit();
        self.edge_mlp.deinit();
        self.node_mlp.deinit();
    }
};

const GpuWorkspace = struct {
    allocator: Allocator,
    senders: metal.ScratchBuf = .{},
    receivers: metal.ScratchBuf = .{},
    recv_ptr: metal.ScratchBuf = .{},
    recv_idx: metal.ScratchBuf = .{},
    send_ptr: metal.ScratchBuf = .{},
    send_idx: metal.ScratchBuf = .{},
    env: metal.ScratchBuf = .{},
    node_in: metal.ScratchBuf = .{},
    edge_in: metal.ScratchBuf = .{},
    cond_bias: metal.ScratchBuf = .{},
    h_a: metal.ScratchBuf = .{},
    h_b: metal.ScratchBuf = .{},
    h_cond: metal.ScratchBuf = .{},
    e_a: metal.ScratchBuf = .{},
    e_b: metal.ScratchBuf = .{},
    recv_agg: metal.ScratchBuf = .{},
    send_agg: metal.ScratchBuf = .{},
    h_mean: metal.ScratchBuf = .{},
    f_tmp: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    // Backward scratch
    dh_a: metal.ScratchBuf = .{},
    dh_b: metal.ScratchBuf = .{},
    de_a: metal.ScratchBuf = .{},
    de_b: metal.ScratchBuf = .{},
    d_env: metal.ScratchBuf = .{},
    d_node_cat: metal.ScratchBuf = .{},
    d_edge_cat: metal.ScratchBuf = .{},
    d_e_upd: metal.ScratchBuf = .{},
    d_r_attn: metal.ScratchBuf = .{},
    d_s_attn: metal.ScratchBuf = .{},
    bwd_tmp: [6]metal.ScratchBuf = .{ .{}, .{}, .{}, .{}, .{}, .{} },
    d_edge_in: metal.ScratchBuf = .{},
    enc_node_tape: GpuMlpTape = .{},
    enc_edge_tape: GpuMlpTape = .{},
    layer_tapes: []GpuLayerTape,

    fn init(allocator: Allocator, n_layers: usize) !*GpuWorkspace {
        const ws = try allocator.create(GpuWorkspace);
        errdefer allocator.destroy(ws);
        const lt = try allocator.alloc(GpuLayerTape, n_layers);
        for (lt) |*t| t.* = .{};
        ws.* = .{
            .allocator = allocator,
            .layer_tapes = lt,
        };
        return ws;
    }

    fn deinit(self: *GpuWorkspace) void {
        for (self.layer_tapes) |*t| t.deinit();
        self.allocator.free(self.layer_tapes);
        self.enc_edge_tape.deinit();
        self.enc_node_tape.deinit();
        self.d_edge_in.deinit();
        for (&self.bwd_tmp) |*b| b.deinit();
        self.d_s_attn.deinit();
        self.d_r_attn.deinit();
        self.d_e_upd.deinit();
        self.d_edge_cat.deinit();
        self.d_node_cat.deinit();
        self.d_env.deinit();
        self.de_b.deinit();
        self.de_a.deinit();
        self.dh_b.deinit();
        self.dh_a.deinit();
        for (&self.f_tmp) |*b| b.deinit();
        self.h_mean.deinit();
        self.send_agg.deinit();
        self.recv_agg.deinit();
        self.e_b.deinit();
        self.e_a.deinit();
        self.h_cond.deinit();
        self.h_b.deinit();
        self.h_a.deinit();
        self.cond_bias.deinit();
        self.edge_in.deinit();
        self.node_in.deinit();
        self.env.deinit();
        self.send_idx.deinit();
        self.send_ptr.deinit();
        self.recv_idx.deinit();
        self.recv_ptr.deinit();
        self.receivers.deinit();
        self.senders.deinit();
        self.allocator.destroy(self);
    }
};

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

fn encodeNormedMlpFwdGpu(
    g: *const metal.Engine,
    enc: metal.Encoder,
    nm: *const NormedMlp,
    tape: *GpuMlpTape,
    x_buf: metal.Buffer,
    y_buf: metal.Buffer,
    rows: usize,
    eps: f32,
    save_tape: bool,
) !void {
    const n_l = nm.mlp.layers.len;
    const dim_out = nm.mlp.layers[n_l - 1].out_dim;
    var cur = x_buf;
    for (nm.mlp.layers, 0..) |*l, i| {
        const is_last = (i == n_l - 1);
        const out_len = rows * l.out_dim;
        if (!is_last) {
            if (save_tape) {
                const b_pre = try tape.pre_acts[i].ensureF32(g, out_len);
                const b_act = try tape.acts[i].ensureF32(g, out_len);
                g.encodeGemm(enc, cur, l.gpu_w.?, l.gpu_b.?, b_pre, rows, l.out_dim, l.in_dim, true, false);
                g.encodeSiluFwd(enc, b_pre, b_act, out_len);
                cur = b_act;
            } else {
                const b_act = try tape.acts[i].ensureF32(g, out_len);
                g.encodeGemm(enc, cur, l.gpu_w.?, l.gpu_b.?, b_act, rows, l.out_dim, l.in_dim, true, true);
                cur = b_act;
            }
        } else {
            const b_pn = try tape.pre_norm.ensureF32(g, out_len);
            g.encodeGemm(enc, cur, l.gpu_w.?, l.gpu_b.?, b_pn, rows, l.out_dim, l.in_dim, true, false);
            cur = b_pn;
        }
    }
    const b_ir = try tape.inv_rms.ensureF32(g, rows);
    g.encodeRmsNormFwd(enc, cur, nm.gpu_norm_w.?, y_buf, b_ir, rows, dim_out, eps);
}

fn encodeNormedMlpBwdGpu(
    g: *const metal.Engine,
    enc: metal.Encoder,
    nm: *const NormedMlp,
    tape: *GpuMlpTape,
    bwd_tmp: *[6]metal.ScratchBuf,
    dy_buf: metal.Buffer,
    dx_buf: metal.Buffer,
    rows: usize,
) !void {
    const n_l = nm.mlp.layers.len;
    const dim_out = nm.mlp.layers[n_l - 1].out_dim;
    const b_pn = tape.pre_norm.buf.?;
    const b_ir = tape.inv_rms.buf.?;

    var grad_cur = try bwd_tmp[0].ensureF32(g, rows * dim_out);
    g.encodeRmsNormBwd(enc, b_pn, nm.gpu_norm_w.?, b_ir, dy_buf, grad_cur, rows, dim_out);

    var slot: usize = 1;
    var li: usize = n_l;
    while (li > 0) {
        li -= 1;
        const l = &nm.mlp.layers[li];
        const dst = if (li == 0) dx_buf else try bwd_tmp[slot].ensureF32(g, rows * l.in_dim);
        if (li != 0) slot += 1;
        g.encodeGemm(enc, grad_cur, l.gpu_w.?, null, dst, rows, l.in_dim, l.out_dim, false, false);
        if (li > 0) {
            const g_pre = try bwd_tmp[slot].ensureF32(g, rows * l.in_dim);
            slot += 1;
            g.encodeSiluBwd(enc, tape.pre_acts[li - 1].buf.?, dst, g_pre, rows * l.in_dim);
            grad_cur = g_pre;
        }
    }
}

pub const OrbModel = struct {
    allocator: Allocator,
    cfg: Config,
    pool: *cpu.Pool,
    gpu: ?metal.Engine,
    gpu_ws: ?*GpuWorkspace,
    use_gpu: bool,

    atom_emb: []f32, // [119, D]
    bessel_weights: []f32, // [num_bases]
    bessel_prefactor: f32,
    charge_w: []f32,
    spin_w: []f32,
    ref_energies: []f32, // [118]
    covalent_radii: []f32, // [119]

    encoder_node: NormedMlp,
    encoder_edge: NormedMlp,
    layers: []InteractionLayer,
    energy_mlp: Mlp,
    forces_mlp: ?Mlp,
    confidence_mlp: ?Mlp,
    confidence_bin_edges: []f32,

    pub fn load(allocator: Allocator, weights_path: []const u8, backend: Backend) !OrbModel {
        var store = try st.Store.open(allocator, weights_path);
        defer store.deinit();

        const mtype_str = store.getMeta("model_type") orelse "direct";
        const model_type: ModelType = if (std.mem.eql(u8, mtype_str, "conservative")) .conservative else .direct;

        const e_mean = if (store.get("heads.energy.normalizer.bn.running_mean") != null)
            try store.readScalarF32("heads.energy.normalizer.bn.running_mean")
        else
            parseMetaF32(&store, "energy_norm_mean", 0.0);
        const e_std = if (store.get("heads.energy.normalizer.bn.running_var") != null)
            @sqrt(try store.readScalarF32("heads.energy.normalizer.bn.running_var"))
        else
            parseMetaF32(&store, "energy_norm_std", 1.0);

        const has_forces_head = store.get("heads.forces.mlp.NN-0.weight") != null;
        const f_mean = if (has_forces_head and store.get("heads.forces.normalizer.bn.running_mean") != null)
            try store.readScalarF32("heads.forces.normalizer.bn.running_mean")
        else
            parseMetaF32(&store, "force_norm_mean", 0.0);
        const f_std = if (has_forces_head and store.get("heads.forces.normalizer.bn.running_var") != null)
            @sqrt(try store.readScalarF32("heads.forces.normalizer.bn.running_var"))
        else
            parseMetaF32(&store, "force_norm_std", 1.0);

        const zbl_agg_str = store.getMeta("zbl_node_aggregation") orelse (if (model_type == .conservative) "mean" else "sum");
        const cfg: Config = .{
            .model_type = model_type,
            .latent_dim = parseMetaUsize(&store, "latent_dim", 256),
            .num_elements = parseMetaUsize(&store, "num_elements", 118),
            .num_layers = parseMetaUsize(&store, "num_layers", 5),
            .base_mlp_hidden_dim = parseMetaUsize(&store, "base_mlp_hidden_dim", 1024),
            .base_mlp_depth = parseMetaUsize(&store, "base_mlp_depth", 2),
            .head_mlp_hidden_dim = parseMetaUsize(&store, "head_mlp_hidden_dim", 256),
            .head_mlp_depth = parseMetaUsize(&store, "head_mlp_depth", 1),
            .radius = parseMetaF64(&store, "radius", 6.0),
            .max_num_neighbors = parseMetaUsize(&store, "max_num_neighbors", 120),
            .num_bases = parseMetaUsize(&store, "num_bases", 8),
            .lmax = parseMetaUsize(&store, "lmax", 3),
            .rms_norm_eps = parseMetaF32(&store, "rms_norm_eps", std.math.floatEps(f32)),
            .has_charge_spin_cond = parseMetaBool(&store, "has_charge_spin_cond", store.get("model.conditioner.charge_embedding.W") != null),
            .has_forces_head = has_forces_head,
            .has_confidence_head = store.get("heads.confidence.mlp.NN-0.weight") != null,
            .confidence_num_bins = parseMetaUsize(&store, "confidence_num_bins", 50),
            .force_remove_mean = parseMetaBool(&store, "force_remove_mean", true),
            .force_remove_torque_nonpbc = parseMetaBool(&store, "force_remove_torque_nonpbc", true),
            .zbl_enabled = parseMetaBool(&store, "zbl_enabled", store.get("zbl.covalent_radii") != null),
            .zbl_p = parseMetaF32(&store, "zbl_p", 6.0),
            .zbl_a_exp = parseMetaF32(&store, "zbl_a_exp", 0.300),
            .zbl_a_prefactor = parseMetaF32(&store, "zbl_a_prefactor", 0.4543),
            .zbl_mean_aggregate = std.mem.eql(u8, zbl_agg_str, "mean"),
            .zbl_z_index_offset = @intCast(parseMetaUsize(&store, "zbl_z_index_offset", 1)),
            .energy_norm_mean = e_mean,
            .energy_norm_std = e_std,
            .force_norm_mean = f_mean,
            .force_norm_std = f_std,
        };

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

        const base_n = cfg.base_mlp_depth + 1;
        const head_n = cfg.head_mlp_depth + 1;

        const atom_emb = try store.loadF32Alloc(allocator, "model.atom_emb.embeddings.weight");
        errdefer allocator.free(atom_emb);
        const bessel_weights = try store.loadF32Alloc(allocator, "model.rbf_transform.bessel_weights");
        errdefer allocator.free(bessel_weights);
        const bessel_prefactor = try store.readScalarF32("model.rbf_transform.prefactor");

        const charge_w = if (cfg.has_charge_spin_cond)
            try store.loadF32Alloc(allocator, "model.conditioner.charge_embedding.W")
        else
            try allocator.alloc(f32, 0);
        errdefer allocator.free(charge_w);
        const spin_w = if (cfg.has_charge_spin_cond)
            try store.loadF32Alloc(allocator, "model.conditioner.spin_embedding.W")
        else
            try allocator.alloc(f32, 0);
        errdefer allocator.free(spin_w);

        const ref_energies = try store.loadF32Alloc(allocator, "heads.energy.reference.linear.weight");
        errdefer allocator.free(ref_energies);
        const covalent_radii = if (cfg.zbl_enabled)
            try store.loadF32Alloc(allocator, "zbl.covalent_radii")
        else
            try allocator.alloc(f32, 0);
        errdefer allocator.free(covalent_radii);

        var enc_node = try NormedMlp.load(allocator, &store, gpu_ptr, "model._encoder._node_fn", base_n);
        errdefer enc_node.deinit(allocator);
        var enc_edge = try NormedMlp.load(allocator, &store, gpu_ptr, "model._encoder._edge_fn", base_n);
        errdefer enc_edge.deinit(allocator);

        const layers = try allocator.alloc(InteractionLayer, cfg.num_layers);
        errdefer allocator.free(layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
        }
        for (0..cfg.num_layers) |i| {
            layers[i] = try InteractionLayer.load(allocator, &store, gpu_ptr, i, base_n, cfg.has_charge_spin_cond);
            loaded_layers += 1;
        }

        var energy_mlp = try Mlp.load(allocator, &store, gpu_ptr, "heads.energy.mlp", head_n);
        errdefer energy_mlp.deinit(allocator);
        var forces_mlp: ?Mlp = if (cfg.has_forces_head)
            try Mlp.load(allocator, &store, gpu_ptr, "heads.forces.mlp", head_n)
        else
            null;
        errdefer if (forces_mlp) |*f| f.deinit(allocator);

        var conf_mlp: ?Mlp = if (cfg.has_confidence_head)
            try Mlp.load(allocator, &store, gpu_ptr, "heads.confidence.mlp", head_n)
        else
            null;
        errdefer if (conf_mlp) |*c| c.deinit(allocator);
        const conf_edges = if (cfg.has_confidence_head and store.get("heads.confidence.bin_edges") != null)
            try store.loadF32Alloc(allocator, "heads.confidence.bin_edges")
        else
            try allocator.alloc(f32, 0);
        errdefer allocator.free(conf_edges);

        const gpu_ws: ?*GpuWorkspace = if (gpu_opt != null) try GpuWorkspace.init(allocator, cfg.num_layers) else null;
        errdefer if (gpu_ws) |ws| ws.deinit();

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .pool = pool,
            .gpu = gpu_opt,
            .gpu_ws = gpu_ws,
            .use_gpu = (gpu_opt != null),
            .atom_emb = atom_emb,
            .bessel_weights = bessel_weights,
            .bessel_prefactor = bessel_prefactor,
            .charge_w = charge_w,
            .spin_w = spin_w,
            .ref_energies = ref_energies,
            .covalent_radii = covalent_radii,
            .encoder_node = enc_node,
            .encoder_edge = enc_edge,
            .layers = layers,
            .energy_mlp = energy_mlp,
            .forces_mlp = forces_mlp,
            .confidence_mlp = conf_mlp,
            .confidence_bin_edges = conf_edges,
        };
    }

    pub fn deinit(self: *OrbModel) void {
        self.allocator.free(self.confidence_bin_edges);
        if (self.confidence_mlp) |*c| c.deinit(self.allocator);
        if (self.forces_mlp) |*f| f.deinit(self.allocator);
        self.energy_mlp.deinit(self.allocator);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.encoder_edge.deinit(self.allocator);
        self.encoder_node.deinit(self.allocator);
        self.allocator.free(self.covalent_radii);
        self.allocator.free(self.ref_energies);
        self.allocator.free(self.spin_w);
        self.allocator.free(self.charge_w);
        self.allocator.free(self.bessel_weights);
        self.allocator.free(self.atom_emb);
        if (self.gpu_ws) |ws| ws.deinit();
        if (self.gpu) |*g| g.deinit();
        self.pool.destroy();
        self.* = undefined;
    }

    pub fn backendName(self: *const OrbModel) []const u8 {
        if (self.use_gpu) {
            if (self.gpu) |*g| return g.name();
        }
        return "CPU (SIMD/AMX)";
    }

    fn runLinearOp(
        self: *const OrbModel,
        x: []const f32,
        lw: *const LinearWeights,
        y: []f32,
        m: usize,
        apply_silu: bool,
    ) !void {
        // Dispatch to Metal GPU for sufficiently large batches; tiny M (e.g. energy head M=1)
        // stays on CPU to avoid command-buffer launch overhead.
        if (self.use_gpu and m >= 32 and lw.gpu_w != null and lw.gpu_b != null) {
            const g = &self.gpu.?;
            const bx = try g.bufferFromSlice(x);
            defer bx.deinit();
            const by = try g.allocBuffer(y.len * @sizeOf(f32));
            defer by.deinit();
            try g.runLinear(bx, lw.gpu_w.?, lw.gpu_b.?, by, m, lw.out_dim, lw.in_dim, true, apply_silu);
            @memcpy(y, by.slice(f32)[0..y.len]);
            return;
        }
        cpu.linear(self.pool, x, lw.weight, lw.bias, y, m, lw.out_dim, lw.in_dim, true, 0.0, apply_silu);
    }

    fn runNormedMlpFwd(
        self: *const OrbModel,
        arena: Allocator,
        nm: *const NormedMlp,
        input: []const f32,
        rows: usize,
        out: []f32,
        save_tape: bool,
    ) !?MlpTape {
        const n_l = nm.mlp.layers.len;
        const dim_out = nm.mlp.layers[n_l - 1].out_dim;

        // GPU fused multi-layer MLP + RMSNorm in a SINGLE command buffer!
        if (self.use_gpu and rows >= 16 and nm.gpu_norm_w != null) {
            const g = &self.gpu.?;
            const pool_tok = metal.AutoreleasePool.push();
            defer pool_tok.pop();

            const bx = try g.bufferFromSlice(input);
            defer bx.deinit();
            var h_bufs: [4]metal.Buffer = undefined;
            var pre_bufs: [4]metal.Buffer = undefined;
            var n_h: usize = 0;
            defer for (h_bufs[0..n_h]) |b| b.deinit();
            var n_pre: usize = 0;
            defer for (pre_bufs[0..n_pre]) |b| b.deinit();

            const cb = try g.commandBuffer();
            const enc = try cb.encoder();

            var cur_in = bx;
            for (nm.mlp.layers, 0..) |*l, i| {
                const is_last = (i == n_l - 1);
                const out_len = rows * l.out_dim;
                if (!is_last and save_tape) {
                    const b_pre = try g.allocBuffer(out_len * @sizeOf(f32));
                    pre_bufs[n_pre] = b_pre;
                    n_pre += 1;
                    g.encodeGemm(enc, cur_in, l.gpu_w.?, l.gpu_b.?, b_pre, rows, l.out_dim, l.in_dim, true, false);
                    const b_act = try g.allocBuffer(out_len * @sizeOf(f32));
                    h_bufs[n_h] = b_act;
                    n_h += 1;
                    // Compute linear once into b_pre, then apply fused silu_fwd -> b_act
                    g.encodeSiluFwd(enc, b_pre, b_act, out_len);
                    cur_in = b_act;
                } else {
                    const b_out = try g.allocBuffer(out_len * @sizeOf(f32));
                    h_bufs[n_h] = b_out;
                    n_h += 1;
                    g.encodeGemm(enc, cur_in, l.gpu_w.?, l.gpu_b.?, b_out, rows, l.out_dim, l.in_dim, true, !is_last);
                    cur_in = b_out;
                }
            }
            const b_y = try g.allocBuffer(rows * dim_out * @sizeOf(f32));
            defer b_y.deinit();
            const b_ir = try g.allocBuffer(rows * @sizeOf(f32));
            defer b_ir.deinit();
            g.encodeRmsNormFwd(enc, cur_in, nm.gpu_norm_w.?, b_y, b_ir, rows, dim_out, self.cfg.rms_norm_eps);
            enc.end();
            cb.commit();
            try cb.wait();

            @memcpy(out, b_y.slice(f32)[0 .. rows * dim_out]);
            if (!save_tape) return null;

            const inputs = try arena.alloc([]f32, n_l);
            const pre_acts = try arena.alloc([]f32, n_l - 1);
            inputs[0] = @constCast(input);
            for (0..n_l - 1) |i| {
                const len = rows * nm.mlp.layers[i].out_dim;
                const a_copy = try arena.alloc(f32, len);
                @memcpy(a_copy, h_bufs[i].slice(f32)[0..len]);
                inputs[i + 1] = a_copy;
                const p_copy = try arena.alloc(f32, len);
                @memcpy(p_copy, pre_bufs[i].slice(f32)[0..len]);
                pre_acts[i] = p_copy;
            }
            const pre_norm = try arena.alloc(f32, rows * dim_out);
            @memcpy(pre_norm, h_bufs[n_l - 1].slice(f32)[0 .. rows * dim_out]);
            const inv_rms = try arena.alloc(f32, rows);
            @memcpy(inv_rms, b_ir.slice(f32)[0..rows]);
            return .{ .inputs = inputs, .pre_acts = pre_acts, .pre_norm = pre_norm, .inv_rms = inv_rms };
        }

        // CPU path (Accelerate AMX / SIMD)
        var cur = input;
        var inputs: [][]f32 = &.{};
        var pre_acts: [][]f32 = &.{};
        if (save_tape) {
            inputs = try arena.alloc([]f32, n_l);
            pre_acts = try arena.alloc([]f32, n_l - 1);
            inputs[0] = @constCast(input);
        }
        var pre_norm: []f32 = undefined;
        for (nm.mlp.layers, 0..) |*l, i| {
            const is_last = (i == n_l - 1);
            const len = rows * l.out_dim;
            if (!is_last) {
                const buf = try arena.alloc(f32, len);
                if (save_tape) {
                    cpu.linear(self.pool, cur, l.weight, l.bias, buf, rows, l.out_dim, l.in_dim, true, 0.0, false);
                    pre_acts[i] = buf;
                    const act = try arena.alloc(f32, len);
                    for (0..len) |j| act[j] = om.silu(buf[j]);
                    inputs[i + 1] = act;
                    cur = act;
                } else {
                    cpu.linear(self.pool, cur, l.weight, l.bias, buf, rows, l.out_dim, l.in_dim, true, 0.0, true);
                    cur = buf;
                }
            } else {
                pre_norm = try arena.alloc(f32, len);
                cpu.linear(self.pool, cur, l.weight, l.bias, pre_norm, rows, l.out_dim, l.in_dim, true, 0.0, false);
            }
        }
        const inv_rms = if (save_tape) try arena.alloc(f32, rows) else null;
        cpu.rmsNormFwd(self.pool, pre_norm, nm.norm_w, out, inv_rms, rows, dim_out, self.cfg.rms_norm_eps);
        if (!save_tape) return null;
        return .{ .inputs = inputs, .pre_acts = pre_acts, .pre_norm = pre_norm, .inv_rms = inv_rms.? };
    }

    fn runNormedMlpBwd(
        self: *const OrbModel,
        arena: Allocator,
        nm: *const NormedMlp,
        tape: *const MlpTape,
        dy: []const f32,
        dx_out: []f32,
        rows: usize,
    ) !void {
        const n_l = nm.mlp.layers.len;
        const dim_out = nm.mlp.layers[n_l - 1].out_dim;

        // GPU fused RMSNorm bwd + multi-layer linear bwd + SiLU bwd in ONE command buffer!
        if (self.use_gpu and rows >= 16 and nm.gpu_norm_w != null) {
            const g = &self.gpu.?;
            const pool_tok = metal.AutoreleasePool.push();
            defer pool_tok.pop();

            const b_pn = try g.bufferFromSlice(tape.pre_norm);
            defer b_pn.deinit();
            const b_ir = try g.bufferFromSlice(tape.inv_rms);
            defer b_ir.deinit();
            const b_dy = try g.bufferFromSlice(dy);
            defer b_dy.deinit();

            var tmp_bufs: [8]metal.Buffer = undefined;
            var n_tmp: usize = 0;
            defer for (tmp_bufs[0..n_tmp]) |b| b.deinit();

            const cb = try g.commandBuffer();
            const enc = try cb.encoder();

            var grad_cur = try g.allocBuffer(rows * dim_out * @sizeOf(f32));
            tmp_bufs[n_tmp] = grad_cur;
            n_tmp += 1;
            g.encodeRmsNormBwd(enc, b_pn, nm.gpu_norm_w.?, b_ir, b_dy, grad_cur, rows, dim_out);

            var li: usize = n_l;
            while (li > 0) {
                li -= 1;
                const l = &nm.mlp.layers[li];
                const g_in = try g.allocBuffer(rows * l.in_dim * @sizeOf(f32));
                tmp_bufs[n_tmp] = g_in;
                n_tmp += 1;
                g.encodeGemm(enc, grad_cur, l.gpu_w.?, null, g_in, rows, l.in_dim, l.out_dim, false, false);
                if (li > 0) {
                    const b_pa = try g.bufferFromSlice(tape.pre_acts[li - 1]);
                    tmp_bufs[n_tmp] = b_pa;
                    n_tmp += 1;
                    const g_pre = try g.allocBuffer(rows * l.in_dim * @sizeOf(f32));
                    tmp_bufs[n_tmp] = g_pre;
                    n_tmp += 1;
                    g.encodeSiluBwd(enc, b_pa, g_in, g_pre, rows * l.in_dim);
                    grad_cur = g_pre;
                } else {
                    grad_cur = g_in;
                }
            }
            enc.end();
            cb.commit();
            try cb.wait();
            @memcpy(dx_out, grad_cur.slice(f32)[0..dx_out.len]);
            return;
        }

        // CPU path
        var cur_grad = try arena.alloc(f32, rows * dim_out);
        cpu.rmsNormBwd(self.pool, tape.pre_norm, nm.norm_w, tape.inv_rms, dy, cur_grad, rows, dim_out);

        var li: usize = n_l;
        while (li > 0) {
            li -= 1;
            const l = &nm.mlp.layers[li];
            const dst = if (li == 0) dx_out else try arena.alloc(f32, rows * l.in_dim);
            cpu.linear(self.pool, cur_grad, l.weight, null, dst, rows, l.in_dim, l.out_dim, false, 0.0, false);
            if (li > 0) {
                cpu.siluBwd(self.pool, tape.pre_acts[li - 1], dst, dst);
                cur_grad = dst;
            }
        }
    }

    pub fn eval(
        self: *const OrbModel,
        atomic_numbers: []const u8,
        coords: []const f32,
        opts: EvalOptions,
    ) !EvalResult {
        var timer_io: std.Io.Threaded = .init_single_threaded;
        const t0 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();

        const n_nodes = atomic_numbers.len;
        if (coords.len != n_nodes * 3) return error.ShapeMismatch;

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const is_periodic = opts.pbc[0] or opts.pbc[1] or opts.pbc[2];
        const g = try graph_mod.buildNeighborGraph(arena, coords, n_nodes, .{
            .radius = self.cfg.radius,
            .max_num_neighbors = self.cfg.max_num_neighbors,
            .pbc = opts.pbc,
            .cell = opts.cell,
        });
        const n_edges = g.n_edges;
        const D = self.cfg.latent_dim;
        const n_rbf = self.cfg.num_bases;
        const n_ang: usize = (self.cfg.lmax + 1) * (self.cfg.lmax + 1); // 16
        const edge_in_dim = n_rbf * n_ang; // 128
        const r_max_f32: f32 = @floatCast(self.cfg.radius);

        const need_vjp = (self.cfg.model_type == .conservative and opts.compute_forces);

        // 1. Geometric edge features: cutoff envelope, Bessel RBF, SphericalHarmonics, outer product
        const env = try arena.alloc(f32, n_edges);
        const denv_dd: []f32 = if (need_vjp) try arena.alloc(f32, n_edges) else &.{};
        const rbf: []f32 = if (need_vjp) try arena.alloc(f32, n_edges * n_rbf) else &.{};
        const sh_all: []f32 = if (need_vjp) try arena.alloc(f32, n_edges * n_ang) else &.{};
        const unit_vec: []f32 = if (need_vjp) try arena.alloc(f32, n_edges * 3) else &.{};
        const edge_in = try arena.alloc(f32, n_edges * edge_in_dim);

        for (0..n_edges) |e| {
            const vx = g.vectors[e * 3 + 0];
            const vy = g.vectors[e * 3 + 1];
            const vz = g.vectors[e * 3 + 2];
            const dist = g.distances[e];
            const cut = om.poly4Cutoff(dist, r_max_f32);
            env[e] = cut.val;
            if (need_vjp) denv_dd[e] = cut.deriv;

            const inv_d: f32 = if (dist > 1.0e-12) 1.0 / dist else 0.0;
            const ux = vx * inv_d;
            const uy = vy * inv_d;
            const uz = vz * inv_d;
            if (need_vjp) {
                unit_vec[e * 3 + 0] = ux;
                unit_vec[e * 3 + 1] = uy;
                unit_vec[e * 3 + 2] = uz;
            }

            var sh_loc: [16]f32 = undefined;
            om.sphericalHarmonicsL3(ux, uy, uz, &sh_loc);
            if (need_vjp) @memcpy(sh_all[e * 16 ..][0..16], &sh_loc);

            const base = e * edge_in_dim;
            for (0..n_rbf) |k| {
                const wk = self.bessel_weights[k];
                const rv: f32 = if (dist > 1.0e-12)
                    self.bessel_prefactor * @sin(wk * dist) * inv_d
                else
                    self.bessel_prefactor * wk;
                if (need_vjp) rbf[e * n_rbf + k] = rv;
                const sc = cut.val * rv;
                const row_off = base + k * 16;
                inline for (0..16) |m| edge_in[row_off + m] = sc * sh_loc[m];
            }
        }

        // 2. Node atom embedding + ChargeSpinConditioner
        const node_in = try arena.alloc(f32, n_nodes * D);
        for (0..n_nodes) |i| {
            const z = @min(@as(usize, atomic_numbers[i]), self.cfg.num_elements);
            @memcpy(node_in[i * D ..][0..D], self.atom_emb[z * D ..][0..D]);
        }
        const cond_vec: []f32 = if (self.cfg.has_charge_spin_cond) try arena.alloc(f32, D) else &.{};
        if (self.cfg.has_charge_spin_cond) {
            om.chargeSpinEmbed(opts.total_charge, opts.spin_multiplicity, self.charge_w, self.spin_w, cond_vec);
        }

        // 3–6. Fast single-command-buffer Metal GPU path (persistent weights & scratch pool)
        const use_fused_gpu = self.use_gpu and self.gpu_ws != null and n_nodes >= 16 and n_edges >= 16 and !opts.compute_confidence;
        if (use_fused_gpu) {
            const mtl = &self.gpu.?;
            const ws = self.gpu_ws.?;
            const pool_tok = metal.AutoreleasePool.push();
            defer pool_tok.pop();

            // Build deterministic CSR lists once per graph build (zero atomics on GPU!)
            const recv_csr = try buildCsr(arena, n_nodes, g.receivers);
            const send_csr = try buildCsr(arena, n_nodes, g.senders);

            const b_senders = try ws.senders.uploadU32(mtl, g.senders);
            const b_receivers = try ws.receivers.uploadU32(mtl, g.receivers);
            const b_recv_ptr = try ws.recv_ptr.uploadU32(mtl, recv_csr.ptr);
            const b_recv_idx = try ws.recv_idx.uploadU32(mtl, recv_csr.idx);
            const b_send_ptr = try ws.send_ptr.uploadU32(mtl, send_csr.ptr);
            const b_send_idx = try ws.send_idx.uploadU32(mtl, send_csr.idx);
            const b_env = try ws.env.uploadF32(mtl, env);
            const b_node_in = try ws.node_in.uploadF32(mtl, node_in);
            const b_edge_in = try ws.edge_in.uploadF32(mtl, edge_in);

            const b_h_a = try ws.h_a.ensureF32(mtl, n_nodes * D);
            const b_h_b = try ws.h_b.ensureF32(mtl, n_nodes * D);
            const b_h_cond = try ws.h_cond.ensureF32(mtl, n_nodes * D);
            const b_e_a = try ws.e_a.ensureF32(mtl, n_edges * D);
            const b_e_b = try ws.e_b.ensureF32(mtl, n_edges * D);
            const b_recv_agg = try ws.recv_agg.ensureF32(mtl, n_nodes * D);
            const b_send_agg = try ws.send_agg.ensureF32(mtl, n_nodes * D);
            const b_h_mean = try ws.h_mean.ensureF32(mtl, D);

            // Command Buffer #1: ENTIRE forward pass (encoder + all 5 layers + mean pool + direct forces!)
            const cb_fwd = try mtl.commandBuffer();
            const enc_fwd = try cb_fwd.encoder();

            try encodeNormedMlpFwdGpu(mtl, enc_fwd, &self.encoder_node, &ws.enc_node_tape, b_node_in, b_h_a, n_nodes, self.cfg.rms_norm_eps, false);
            try encodeNormedMlpFwdGpu(mtl, enc_fwd, &self.encoder_edge, &ws.enc_edge_tape, b_edge_in, b_e_a, n_edges, self.cfg.rms_norm_eps, need_vjp);

            var cur_h = b_h_a;
            var next_h = b_h_b;
            var cur_e = b_e_a;
            var next_e = b_e_b;

            for (self.layers, 0..) |*layer, li| {
                const lt = &ws.layer_tapes[li];
                const hc_buf = if (layer.cond_node_proj) |*cp| blk: {
                    const cb_arr = try arena.alloc(f32, D);
                    for (0..D) |j| {
                        var s: f32 = cp.bias[j];
                        const wr = cp.weight.ptr + j * D;
                        for (0..D) |k| s = @mulAdd(f32, wr[k], cond_vec[k], s);
                        cb_arr[j] = s;
                    }
                    const b_cb = try lt.cond_bias.uploadF32(mtl, cb_arr);
                    mtl.encodeAddBiasRow(enc_fwd, cur_h, b_cb, b_h_cond, n_nodes, D);
                    break :blk b_h_cond;
                } else cur_h;

                const b_rs = try lt.r_sig.ensureF32(mtl, n_edges);
                const b_ss = try lt.s_sig.ensureF32(mtl, n_edges);
                const b_ra = try lt.r_attn.ensureF32(mtl, n_edges);
                const b_sa = try lt.s_attn.ensureF32(mtl, n_edges);
                mtl.encodeAttnGates(
                    enc_fwd,
                    cur_e,
                    layer.recv_attn.gpu_w.?,
                    layer.recv_attn.gpu_b.?,
                    layer.send_attn.gpu_w.?,
                    layer.send_attn.gpu_b.?,
                    b_env,
                    b_rs,
                    b_ss,
                    b_ra,
                    b_sa,
                    n_edges,
                    D,
                );

                const b_ec = try lt.edge_cat.ensureF32(mtl, n_edges * 3 * D);
                mtl.encodeEdgeConcat3(enc_fwd, cur_e, hc_buf, b_senders, b_receivers, b_ec, n_edges, D);

                const b_eu = try lt.edge_upd.ensureF32(mtl, n_edges * D);
                try encodeNormedMlpFwdGpu(mtl, enc_fwd, &layer.edge_mlp, &lt.edge_mlp, b_ec, b_eu, n_edges, self.cfg.rms_norm_eps, need_vjp);

                mtl.encodeCsrScatterAgg(
                    enc_fwd,
                    b_eu,
                    b_ra,
                    b_sa,
                    b_recv_ptr,
                    b_recv_idx,
                    b_send_ptr,
                    b_send_idx,
                    b_recv_agg,
                    b_send_agg,
                    n_nodes,
                    n_edges,
                    D,
                );

                const b_nc = try lt.node_cat.ensureF32(mtl, n_nodes * 3 * D);
                mtl.encodeNodeConcat3(enc_fwd, hc_buf, b_recv_agg, b_send_agg, b_nc, n_nodes, D);

                try encodeNormedMlpFwdGpu(mtl, enc_fwd, &layer.node_mlp, &lt.node_mlp, b_nc, next_h, n_nodes, self.cfg.rms_norm_eps, need_vjp);

                // In-place residual: next_h = hc_buf + next_h; next_e = cur_e + b_eu
                mtl.encodeAddVec(enc_fwd, hc_buf, next_h, next_h, n_nodes * D);
                mtl.encodeAddVec(enc_fwd, cur_e, b_eu, next_e, n_edges * D);

                const tmp_h = cur_h;
                cur_h = next_h;
                next_h = tmp_h;
                const tmp_e = cur_e;
                cur_e = next_e;
                next_e = tmp_e;
            }

            mtl.encodeMeanPool(enc_fwd, cur_h, b_h_mean, n_nodes, D);

            var f_head_buf: ?metal.Buffer = null;
            if (opts.compute_forces and self.cfg.model_type == .direct) {
                const fmlp = self.forces_mlp orelse return error.MissingForcesHead;
                var cur_f = cur_h;
                for (fmlp.layers, 0..) |*l, i| {
                    const is_last = (i == fmlp.layers.len - 1);
                    const b_out = try ws.f_tmp[i].ensureF32(mtl, n_nodes * l.out_dim);
                    mtl.encodeGemm(enc_fwd, cur_f, l.gpu_w.?, l.gpu_b.?, b_out, n_nodes, l.out_dim, l.in_dim, true, !is_last);
                    cur_f = b_out;
                }
                f_head_buf = cur_f;
            }

            enc_fwd.end();
            cb_fwd.commit();
            try cb_fwd.wait();

            // Tiny CPU step: EnergyHead (M=1) + reference energy + ZBL
            const h_mean_gpu = b_h_mean.slice(f32)[0..D];
            const emlp_n = self.energy_mlp.layers.len;
            var e_cur: []const f32 = h_mean_gpu;
            const e_pre: [][]f32 = if (need_vjp) try arena.alloc([]f32, emlp_n - 1) else &.{};
            for (self.energy_mlp.layers, 0..) |*l, i| {
                const is_last = (i == emlp_n - 1);
                const buf = try arena.alloc(f32, l.out_dim);
                cpu.linear(self.pool, e_cur, l.weight, l.bias, buf, 1, l.out_dim, l.in_dim, true, 0.0, false);
                if (!is_last) {
                    if (need_vjp) {
                        e_pre[i] = buf;
                        const act = try arena.alloc(f32, l.out_dim);
                        for (0..l.out_dim) |j| act[j] = om.silu(buf[j]);
                        e_cur = act;
                    } else {
                        for (0..l.out_dim) |j| buf[j] = om.silu(buf[j]);
                        e_cur = buf;
                    }
                } else {
                    e_cur = buf;
                }
            }
            const e_raw = e_cur[0];
            var interaction_e: f64 = (@as(f64, e_raw) * @as(f64, self.cfg.energy_norm_std) + @as(f64, self.cfg.energy_norm_mean)) * @as(f64, @floatFromInt(n_nodes));
            var ref_e: f64 = 0.0;
            for (atomic_numbers) |z| {
                if (z < self.ref_energies.len) ref_e += @as(f64, self.ref_energies[z]);
            }

            var forces_out: []f32 = &.{};
            if (opts.compute_forces) {
                forces_out = try self.allocator.alloc(f32, n_nodes * 3);
                errdefer self.allocator.free(forces_out);
                @memset(forces_out, 0.0);
            }

            var zbl_e: f64 = 0.0;
            if (self.cfg.zbl_enabled) {
                zbl_e = om.computeZbl(
                    atomic_numbers,
                    g.senders,
                    g.receivers,
                    g.vectors,
                    g.distances,
                    self.covalent_radii,
                    self.cfg.zbl_p,
                    self.cfg.zbl_a_exp,
                    self.cfg.zbl_a_prefactor,
                    self.cfg.zbl_z_index_offset,
                    self.cfg.zbl_mean_aggregate,
                    if (opts.compute_forces) forces_out else null,
                );
                interaction_e += zbl_e;
            }

            if (opts.compute_forces) {
                if (self.cfg.model_type == .direct) {
                    const fh_slice = f_head_buf.?.slice(f32)[0 .. n_nodes * 3];
                    const f_head = try arena.alloc(f32, n_nodes * 3);
                    for (0..n_nodes * 3) |i| {
                        f_head[i] = fh_slice[i] * self.cfg.force_norm_std + self.cfg.force_norm_mean;
                    }
                    om.removeNetForceAndTorque(
                        coords,
                        f_head,
                        self.cfg.force_remove_mean,
                        self.cfg.force_remove_torque_nonpbc and !is_periodic,
                    );
                    for (0..n_nodes * 3) |i| forces_out[i] += f_head[i];
                } else {
                    // Conservative VJP: EnergyHead bwd on CPU (~1 us) -> ENTIRE GNN bwd in Command Buffer #2!
                    var d_e_grad = try arena.alloc(f32, 1);
                    d_e_grad[0] = self.cfg.energy_norm_std * @as(f32, @floatFromInt(n_nodes));
                    var li_e: usize = emlp_n;
                    while (li_e > 0) {
                        li_e -= 1;
                        const l = &self.energy_mlp.layers[li_e];
                        const dst = try arena.alloc(f32, l.in_dim);
                        cpu.linear(self.pool, d_e_grad, l.weight, null, dst, 1, l.in_dim, l.out_dim, false, 0.0, false);
                        if (li_e > 0) {
                            for (0..l.in_dim) |j| dst[j] = om.siluBwd(e_pre[li_e - 1][j], dst[j]);
                        }
                        d_e_grad = dst;
                    }

                    const b_dh_a = try ws.dh_a.ensureF32(mtl, n_nodes * D);
                    const b_dh_b = try ws.dh_b.ensureF32(mtl, n_nodes * D);
                    const b_de_a = try ws.de_a.ensureF32(mtl, n_edges * D);
                    const b_de_b = try ws.de_b.ensureF32(mtl, n_edges * D);
                    const b_d_env = try ws.d_env.ensureF32(mtl, n_edges);
                    const b_d_nc = try ws.d_node_cat.ensureF32(mtl, n_nodes * 3 * D);
                    const b_d_ec = try ws.d_edge_cat.ensureF32(mtl, n_edges * 3 * D);
                    const b_d_eu = try ws.d_e_upd.ensureF32(mtl, n_edges * D);
                    const b_d_ra = try ws.d_r_attn.ensureF32(mtl, n_edges);
                    const b_d_sa = try ws.d_s_attn.ensureF32(mtl, n_edges);
                    const b_d_edge_in = try ws.d_edge_in.ensureF32(mtl, n_edges * edge_in_dim);

                    const dh_init = b_dh_a.slice(f32)[0 .. n_nodes * D];
                    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_nodes));
                    for (0..n_nodes) |ni| {
                        for (0..D) |k| dh_init[ni * D + k] = d_e_grad[k] * inv_n;
                    }
                    @memset(b_de_a.slice(f32)[0 .. n_edges * D], 0.0);
                    @memset(b_d_env.slice(f32)[0..n_edges], 0.0);

                    const cb_bwd = try mtl.commandBuffer();
                    const enc_bwd = try cb_bwd.encoder();

                    var cur_dh = b_dh_a;
                    var next_dh = b_dh_b;
                    var cur_de = b_de_a;
                    var next_de = b_de_b;

                    var l_idx: usize = self.layers.len;
                    while (l_idx > 0) {
                        l_idx -= 1;
                        const layer = &self.layers[l_idx];
                        const lt = &ws.layer_tapes[l_idx];

                        try encodeNormedMlpBwdGpu(mtl, enc_bwd, &layer.node_mlp, &lt.node_mlp, &ws.bwd_tmp, cur_dh, b_d_nc, n_nodes);
                        mtl.encodeBwdEupd(
                            enc_bwd,
                            b_d_nc,
                            cur_de,
                            lt.edge_upd.buf.?,
                            lt.r_attn.buf.?,
                            lt.s_attn.buf.?,
                            b_senders,
                            b_receivers,
                            b_d_eu,
                            b_d_ra,
                            b_d_sa,
                            n_edges,
                            D,
                        );
                        try encodeNormedMlpBwdGpu(mtl, enc_bwd, &layer.edge_mlp, &lt.edge_mlp, &ws.bwd_tmp, b_d_eu, b_d_ec, n_edges);
                        mtl.encodeBwdNodeAccum(
                            enc_bwd,
                            cur_dh,
                            b_d_nc,
                            b_d_ec,
                            b_recv_ptr,
                            b_recv_idx,
                            b_send_ptr,
                            b_send_idx,
                            next_dh,
                            n_nodes,
                            n_edges,
                            D,
                        );
                        mtl.encodeBwdEdgeAccum(
                            enc_bwd,
                            cur_de,
                            b_d_ec,
                            lt.r_sig.buf.?,
                            lt.s_sig.buf.?,
                            b_d_ra,
                            b_d_sa,
                            b_env,
                            layer.recv_attn.gpu_w.?,
                            layer.send_attn.gpu_w.?,
                            next_de,
                            b_d_env,
                            n_edges,
                            D,
                        );
                        const tmp_dh = cur_dh;
                        cur_dh = next_dh;
                        next_dh = tmp_dh;
                        const tmp_de = cur_de;
                        cur_de = next_de;
                        next_de = tmp_de;
                    }

                    try encodeNormedMlpBwdGpu(mtl, enc_bwd, &self.encoder_edge, &ws.enc_edge_tape, &ws.bwd_tmp, cur_de, b_d_edge_in, n_edges);
                    enc_bwd.end();
                    cb_bwd.commit();
                    try cb_bwd.wait();

                    const d_edge_in = b_d_edge_in.slice(f32)[0 .. n_edges * edge_in_dim];
                    const d_env_gpu = b_d_env.slice(f32)[0..n_edges];
                    for (0..n_edges) |e| {
                        const dist = g.distances[e];
                        if (dist <= 1.0e-12) continue;
                        const inv_d = 1.0 / dist;
                        const inv_d2 = inv_d * inv_d;
                        const ux = unit_vec[e * 3 + 0];
                        const uy = unit_vec[e * 3 + 1];
                        const uz = unit_vec[e * 3 + 2];
                        const ce = env[e];
                        const base = e * edge_in_dim;

                        var d_env_e = d_env_gpu[e];
                        var d_dist: f32 = 0.0;
                        var d_sh: [16]f32 = @splat(0.0);

                        for (0..n_rbf) |k| {
                            const rk = rbf[e * n_rbf + k];
                            const row_off = base + k * 16;
                            var d_rk: f32 = 0.0;
                            inline for (0..16) |m| {
                                const dei = d_edge_in[row_off + m];
                                const sm = sh_all[e * 16 + m];
                                d_env_e += dei * rk * sm;
                                d_rk += dei * ce * sm;
                                d_sh[m] += dei * ce * rk;
                            }
                            const wk = self.bessel_weights[k];
                            const drbf_dd = self.bessel_prefactor * (wk * @cos(wk * dist) * inv_d - @sin(wk * dist) * inv_d2);
                            d_dist += d_rk * drbf_dd;
                        }
                        d_dist += d_env_e * denv_dd[e];

                        const d_u = om.sphericalHarmonicsL3Bwd(ux, uy, uz, &d_sh);
                        const dot_du_u = d_u[0] * ux + d_u[1] * uy + d_u[2] * uz;
                        const dvx = (d_u[0] - dot_du_u * ux) * inv_d + d_dist * ux;
                        const dvy = (d_u[1] - dot_du_u * uy) * inv_d + d_dist * uy;
                        const dvz = (d_u[2] - dot_du_u * uz) * inv_d + d_dist * uz;

                        const s = g.senders[e];
                        const t = g.receivers[e];
                        forces_out[s * 3 + 0] += dvx;
                        forces_out[s * 3 + 1] += dvy;
                        forces_out[s * 3 + 2] += dvz;
                        forces_out[t * 3 + 0] -= dvx;
                        forces_out[t * 3 + 1] -= dvy;
                        forces_out[t * 3 + 2] -= dvz;
                    }
                }
            }

            const t1_gpu = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();
            return .{
                .allocator = self.allocator,
                .energy_ev = interaction_e + ref_e,
                .interaction_energy_ev = interaction_e,
                .reference_energy_ev = ref_e,
                .zbl_energy_ev = zbl_e,
                .forces = forces_out,
                .confidence = &.{},
                .n_edges = n_edges,
                .elapsed_ms = @as(f64, @floatFromInt(t1_gpu - t0)) / 1.0e6,
            };
        }

        // 3. Encoder (node_in does not depend on coords, so no node encoder tape needed!)
        var h = try arena.alloc(f32, n_nodes * D);
        _ = try self.runNormedMlpFwd(arena, &self.encoder_node, node_in, n_nodes, h, false);

        var e_feat = try arena.alloc(f32, n_edges * D);
        const enc_edge_tape = if (n_edges > 0)
            try self.runNormedMlpFwd(arena, &self.encoder_edge, edge_in, n_edges, e_feat, need_vjp)
        else
            null;

        // 4. Interaction layers
        var layer_tapes: []LayerTape = if (need_vjp) try arena.alloc(LayerTape, self.layers.len) else &.{};
        const recv_agg = try arena.alloc(f32, n_nodes * D);
        const send_agg = try arena.alloc(f32, n_nodes * D);
        const cond_bias: []f32 = if (self.cfg.has_charge_spin_cond) try arena.alloc(f32, D) else &.{};

        for (self.layers, 0..) |*layer, li| {
            // Additive node conditioning
            const h_cond = if (layer.cond_node_proj) |*cp| blk: {
                for (0..D) |j| {
                    var s: f32 = cp.bias[j];
                    const wr = cp.weight.ptr + j * D;
                    for (0..D) |k| s = @mulAdd(f32, wr[k], cond_vec[k], s);
                    cond_bias[j] = s;
                }
                const hc = try arena.alloc(f32, n_nodes * D);
                for (0..n_nodes) |i| {
                    for (0..D) |j| hc[i * D + j] = h[i * D + j] + cond_bias[j];
                }
                break :blk hc;
            } else h;

            const r_sig: []f32 = if (need_vjp) try arena.alloc(f32, n_edges) else &.{};
            const s_sig: []f32 = if (need_vjp) try arena.alloc(f32, n_edges) else &.{};
            const r_attn = try arena.alloc(f32, n_edges);
            const s_attn = try arena.alloc(f32, n_edges);

            // Attention gates: sigmoid(e @ w + b) * cutoff
            if (n_edges > 0) {
                const wr = layer.recv_attn.weight;
                const br = layer.recv_attn.bias[0];
                const ws = layer.send_attn.weight;
                const bs = layer.send_attn.bias[0];
                for (0..n_edges) |e| {
                    const er = e_feat.ptr + e * D;
                    var lr: f32 = br;
                    var ls: f32 = bs;
                    for (0..D) |k| {
                        const ev = er[k];
                        lr = @mulAdd(f32, ev, wr[k], lr);
                        ls = @mulAdd(f32, ev, ws[k], ls);
                    }
                    const sr = om.sigmoid(lr);
                    const ss = om.sigmoid(ls);
                    if (need_vjp) {
                        r_sig[e] = sr;
                        s_sig[e] = ss;
                    }
                    r_attn[e] = sr * env[e];
                    s_attn[e] = ss * env[e];
                }
            }

            // Edge concat [e, h_cond[s], h_cond[t]] and edge MLP
            const edge_cat = try arena.alloc(f32, n_edges * 3 * D);
            for (0..n_edges) |e| {
                const s = g.senders[e];
                const t = g.receivers[e];
                const dst = edge_cat[e * 3 * D ..];
                @memcpy(dst[0..D], e_feat[e * D ..][0..D]);
                @memcpy(dst[D .. 2 * D], h_cond[s * D ..][0..D]);
                @memcpy(dst[2 * D .. 3 * D], h_cond[t * D ..][0..D]);
            }
            const e_upd = try arena.alloc(f32, n_edges * D);
            const e_tape = if (n_edges > 0)
                try self.runNormedMlpFwd(arena, &layer.edge_mlp, edge_cat, n_edges, e_upd, need_vjp)
            else
                null;

            // Segment sums (recv & send)
            @memset(recv_agg, 0.0);
            @memset(send_agg, 0.0);
            for (0..n_edges) |e| {
                const s = g.senders[e];
                const t = g.receivers[e];
                const ra = r_attn[e];
                const sa = s_attn[e];
                const eu = e_upd.ptr + e * D;
                const rd = recv_agg.ptr + t * D;
                const sd = send_agg.ptr + s * D;
                for (0..D) |k| {
                    rd[k] = @mulAdd(f32, eu[k], ra, rd[k]);
                    sd[k] = @mulAdd(f32, eu[k], sa, sd[k]);
                }
            }

            // Node concat [h_cond, recv_agg, send_agg] and node MLP
            const node_cat = try arena.alloc(f32, n_nodes * 3 * D);
            for (0..n_nodes) |i| {
                const dst = node_cat[i * 3 * D ..];
                @memcpy(dst[0..D], h_cond[i * D ..][0..D]);
                @memcpy(dst[D .. 2 * D], recv_agg[i * D ..][0..D]);
                @memcpy(dst[2 * D .. 3 * D], send_agg[i * D ..][0..D]);
            }
            const h_upd = try arena.alloc(f32, n_nodes * D);
            const n_tape = try self.runNormedMlpFwd(arena, &layer.node_mlp, node_cat, n_nodes, h_upd, need_vjp);

            if (need_vjp) {
                layer_tapes[li] = .{
                    .edge_cat = edge_cat,
                    .node_cat = node_cat,
                    .edge_upd = e_upd,
                    .recv_sig = r_sig,
                    .send_sig = s_sig,
                    .recv_attn = r_attn,
                    .send_attn = s_attn,
                    .edge_mlp = e_tape orelse .{ .inputs = &.{}, .pre_acts = &.{}, .pre_norm = &.{}, .inv_rms = &.{} },
                    .node_mlp = n_tape.?,
                };
            }

            // Residual updates
            const h_next = try arena.alloc(f32, n_nodes * D);
            for (0..n_nodes * D) |i| h_next[i] = h_cond[i] + h_upd[i];
            h = h_next;
            if (n_edges > 0) {
                const e_next = try arena.alloc(f32, n_edges * D);
                for (0..n_edges * D) |i| e_next[i] = e_feat[i] + e_upd[i];
                e_feat = e_next;
            }
        }

        // 5. EnergyHead (mean pool over nodes -> MLP -> denormalize * N + ref + ZBL)
        const h_mean = try arena.alloc(f32, D);
        @memset(h_mean, 0.0);
        if (n_nodes > 0) {
            const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_nodes));
            for (0..n_nodes) |i| {
                for (0..D) |k| h_mean[k] += h[i * D + k];
            }
            for (0..D) |k| h_mean[k] *= inv_n;
        }

        const emlp_n = self.energy_mlp.layers.len;
        var e_cur: []const f32 = h_mean;
        const e_pre: [][]f32 = if (need_vjp) try arena.alloc([]f32, emlp_n - 1) else &.{};
        for (self.energy_mlp.layers, 0..) |*l, i| {
            const is_last = (i == emlp_n - 1);
            const buf = try arena.alloc(f32, l.out_dim);
            cpu.linear(self.pool, e_cur, l.weight, l.bias, buf, 1, l.out_dim, l.in_dim, true, 0.0, false);
            if (!is_last) {
                if (need_vjp) {
                    e_pre[i] = buf;
                    const act = try arena.alloc(f32, l.out_dim);
                    for (0..l.out_dim) |j| act[j] = om.silu(buf[j]);
                    e_cur = act;
                } else {
                    for (0..l.out_dim) |j| buf[j] = om.silu(buf[j]);
                    e_cur = buf;
                }
            } else {
                e_cur = buf;
            }
        }
        const e_raw = e_cur[0];
        var interaction_e: f64 = (@as(f64, e_raw) * @as(f64, self.cfg.energy_norm_std) + @as(f64, self.cfg.energy_norm_mean)) * @as(f64, @floatFromInt(n_nodes));

        var ref_e: f64 = 0.0;
        for (atomic_numbers) |z| {
            if (z < self.ref_energies.len) ref_e += @as(f64, self.ref_energies[z]);
        }

        // 6. Forces (direct ForceHead OR conservative analytical VJP)
        var forces_out: []f32 = &.{};
        if (opts.compute_forces) {
            forces_out = try self.allocator.alloc(f32, n_nodes * 3);
            errdefer self.allocator.free(forces_out);
            @memset(forces_out, 0.0);
        }

        var zbl_e: f64 = 0.0;
        if (self.cfg.zbl_enabled and n_edges > 0) {
            zbl_e = om.computeZbl(
                atomic_numbers,
                g.senders,
                g.receivers,
                g.vectors,
                g.distances,
                self.covalent_radii,
                self.cfg.zbl_p,
                self.cfg.zbl_a_exp,
                self.cfg.zbl_a_prefactor,
                self.cfg.zbl_z_index_offset,
                self.cfg.zbl_mean_aggregate,
                if (opts.compute_forces) forces_out else null,
            );
            interaction_e += zbl_e;
        }

        if (opts.compute_forces) {
            if (self.cfg.model_type == .direct) {
                const fmlp = self.forces_mlp orelse return error.MissingForcesHead;
                var cur_f: []const f32 = h;
                for (fmlp.layers, 0..) |*l, i| {
                    const is_last = (i == fmlp.layers.len - 1);
                    const buf = try arena.alloc(f32, n_nodes * l.out_dim);
                    try self.runLinearOp(cur_f, l, buf, n_nodes, !is_last);
                    cur_f = buf;
                }
                const f_head = try arena.alloc(f32, n_nodes * 3);
                for (0..n_nodes * 3) |i| {
                    f_head[i] = cur_f[i] * self.cfg.force_norm_std + self.cfg.force_norm_mean;
                }
                om.removeNetForceAndTorque(
                    coords,
                    f_head,
                    self.cfg.force_remove_mean,
                    self.cfg.force_remove_torque_nonpbc and !is_periodic,
                );
                for (0..n_nodes * 3) |i| forces_out[i] += f_head[i];
            } else if (n_edges > 0) {
                // Conservative VJP: backprop scalar E_int -> atomic coordinates r!
                var d_e_grad = try arena.alloc(f32, 1);
                d_e_grad[0] = self.cfg.energy_norm_std * @as(f32, @floatFromInt(n_nodes));
                var li: usize = emlp_n;
                while (li > 0) {
                    li -= 1;
                    const l = &self.energy_mlp.layers[li];
                    const dst = try arena.alloc(f32, l.in_dim);
                    cpu.linear(self.pool, d_e_grad, l.weight, null, dst, 1, l.in_dim, l.out_dim, false, 0.0, false);
                    if (li > 0) {
                        for (0..l.in_dim) |j| dst[j] = om.siluBwd(e_pre[li - 1][j], dst[j]);
                    }
                    d_e_grad = dst;
                }

                // Scatter dL/dh_mean to all nodes
                var dh = try arena.alloc(f32, n_nodes * D);
                const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_nodes));
                for (0..n_nodes) |i| {
                    for (0..D) |k| dh[i * D + k] = d_e_grad[k] * inv_n;
                }
                var de = try arena.alloc(f32, n_edges * D);
                @memset(de, 0.0);
                const d_env = try arena.alloc(f32, n_edges);
                @memset(d_env, 0.0);

                // Reusable scratch buffers
                const d_node_cat = try arena.alloc(f32, n_nodes * 3 * D);
                const d_edge_cat = try arena.alloc(f32, n_edges * 3 * D);
                const d_e_upd = try arena.alloc(f32, n_edges * D);

                var l_idx: usize = self.layers.len;
                while (l_idx > 0) {
                    l_idx -= 1;
                    const layer = &self.layers[l_idx];
                    const lt = &layer_tapes[l_idx];

                    // Residual splits: dh_prev = dh, de_prev = de
                    const dh_prev = try arena.alloc(f32, n_nodes * D);
                    @memcpy(dh_prev, dh);
                    const de_prev = try arena.alloc(f32, n_edges * D);
                    @memcpy(de_prev, de);

                    // Backprop node MLP
                    try self.runNormedMlpBwd(arena, &layer.node_mlp, &lt.node_mlp, dh, d_node_cat, n_nodes);
                    for (0..n_nodes) |i| {
                        const dnc = d_node_cat.ptr + i * 3 * D;
                        const dhp = dh_prev.ptr + i * D;
                        for (0..D) |k| dhp[k] += dnc[k];
                    }

                    // Backprop recv_agg & send_agg
                    @memcpy(d_e_upd, de);
                    const d_r_attn = try arena.alloc(f32, n_edges);
                    const d_s_attn = try arena.alloc(f32, n_edges);
                    for (0..n_edges) |e| {
                        const s = g.senders[e];
                        const t = g.receivers[e];
                        const d_recv = d_node_cat.ptr + t * 3 * D + D;
                        const d_send = d_node_cat.ptr + s * 3 * D + 2 * D;
                        const ra = lt.recv_attn[e];
                        const sa = lt.send_attn[e];
                        const eu = lt.edge_upd.ptr + e * D;
                        const deu = d_e_upd.ptr + e * D;
                        var dr_a: f32 = 0.0;
                        var ds_a: f32 = 0.0;
                        for (0..D) |k| {
                            deu[k] = @mulAdd(f32, d_recv[k], ra, @mulAdd(f32, d_send[k], sa, deu[k]));
                            dr_a = @mulAdd(f32, d_recv[k], eu[k], dr_a);
                            ds_a = @mulAdd(f32, d_send[k], eu[k], ds_a);
                        }
                        d_r_attn[e] = dr_a;
                        d_s_attn[e] = ds_a;
                    }

                    // Backprop edge MLP
                    try self.runNormedMlpBwd(arena, &layer.edge_mlp, &lt.edge_mlp, d_e_upd, d_edge_cat, n_edges);
                    for (0..n_edges) |e| {
                        const s = g.senders[e];
                        const t = g.receivers[e];
                        const dec = d_edge_cat.ptr + e * 3 * D;
                        const dep = de_prev.ptr + e * D;
                        const dhs = dh_prev.ptr + s * D;
                        const dht = dh_prev.ptr + t * D;
                        for (0..D) |k| {
                            dep[k] += dec[k];
                            dhs[k] += dec[D + k];
                            dht[k] += dec[2 * D + k];
                        }
                    }

                    // Backprop attention gates -> d_env and de_prev
                    const wr = layer.recv_attn.weight;
                    const ws = layer.send_attn.weight;
                    for (0..n_edges) |e| {
                        const sr = lt.recv_sig[e];
                        const ss = lt.send_sig[e];
                        const dra = d_r_attn[e];
                        const dsa = d_s_attn[e];
                        d_env[e] += dra * sr + dsa * ss;
                        const dlr = dra * env[e] * sr * (1.0 - sr);
                        const dls = dsa * env[e] * ss * (1.0 - ss);
                        const dep = de_prev.ptr + e * D;
                        for (0..D) |k| {
                            dep[k] = @mulAdd(f32, dlr, wr[k], @mulAdd(f32, dls, ws[k], dep[k]));
                        }
                    }

                    dh = dh_prev;
                    de = de_prev;
                }

                // Backprop edge encoder
                const d_edge_in = try arena.alloc(f32, n_edges * edge_in_dim);
                try self.runNormedMlpBwd(arena, &self.encoder_edge, &enc_edge_tape.?, de, d_edge_in, n_edges);

                // Backprop outer_product_with_cutoff -> RBF, SphericalHarmonics, Cutoff -> vectors -> coords
                // Forces = -dE/dr; since v[e] = r[t] + shift - r[s]: F[s] += dE/dv, F[t] -= dE/dv.
                for (0..n_edges) |e| {
                    const dist = g.distances[e];
                    if (dist <= 1.0e-12) continue;
                    const inv_d = 1.0 / dist;
                    const inv_d2 = inv_d * inv_d;
                    const ux = unit_vec[e * 3 + 0];
                    const uy = unit_vec[e * 3 + 1];
                    const uz = unit_vec[e * 3 + 2];
                    const ce = env[e];
                    const base = e * edge_in_dim;

                    var d_env_e = d_env[e];
                    var d_dist: f32 = 0.0;
                    var d_sh: [16]f32 = @splat(0.0);

                    for (0..n_rbf) |k| {
                        const rk = rbf[e * n_rbf + k];
                        const row_off = base + k * 16;
                        var d_rk: f32 = 0.0;
                        inline for (0..16) |m| {
                            const dei = d_edge_in[row_off + m];
                            const sm = sh_all[e * 16 + m];
                            d_env_e += dei * rk * sm;
                            d_rk += dei * ce * sm;
                            d_sh[m] += dei * ce * rk;
                        }
                        const wk = self.bessel_weights[k];
                        const drbf_dd = self.bessel_prefactor * (wk * @cos(wk * dist) * inv_d - @sin(wk * dist) * inv_d2);
                        d_dist += d_rk * drbf_dd;
                    }
                    d_dist += d_env_e * denv_dd[e];

                    const d_u = om.sphericalHarmonicsL3Bwd(ux, uy, uz, &d_sh);
                    const dot_du_u = d_u[0] * ux + d_u[1] * uy + d_u[2] * uz;
                    const dvx = (d_u[0] - dot_du_u * ux) * inv_d + d_dist * ux;
                    const dvy = (d_u[1] - dot_du_u * uy) * inv_d + d_dist * uy;
                    const dvz = (d_u[2] - dot_du_u * uz) * inv_d + d_dist * uz;

                    const s = g.senders[e];
                    const t = g.receivers[e];
                    forces_out[s * 3 + 0] += dvx;
                    forces_out[s * 3 + 1] += dvy;
                    forces_out[s * 3 + 2] += dvz;
                    forces_out[t * 3 + 0] -= dvx;
                    forces_out[t * 3 + 1] -= dvy;
                    forces_out[t * 3 + 2] -= dvz;
                }
            }
        }

        // 7. Optional ConfidenceHead (expected force error from softmax bin distribution)
        var conf_out: []f32 = &.{};
        if (opts.compute_confidence) {
            if (self.confidence_mlp) |*cmlp| {
                var cur_c: []const f32 = h;
                for (cmlp.layers, 0..) |*l, i| {
                    const is_last = (i == cmlp.layers.len - 1);
                    const buf = try arena.alloc(f32, n_nodes * l.out_dim);
                    try self.runLinearOp(cur_c, l, buf, n_nodes, !is_last);
                    cur_c = buf;
                }
                const n_bins = cmlp.layers[cmlp.layers.len - 1].out_dim;
                conf_out = try self.allocator.alloc(f32, n_nodes);
                for (0..n_nodes) |i| {
                    const row = cur_c[i * n_bins ..][0..n_bins];
                    var mx = row[0];
                    for (row[1..]) |v| if (v > mx) {
                        mx = v;
                    };
                    var denom: f32 = 0.0;
                    var exp_err: f32 = 0.0;
                    for (0..n_bins) |b| {
                        const p = @exp(row[b] - mx);
                        denom += p;
                        const center = if (b + 1 < self.confidence_bin_edges.len)
                            0.5 * (self.confidence_bin_edges[b] + self.confidence_bin_edges[b + 1])
                        else
                            @as(f32, @floatFromInt(b)) / @as(f32, @floatFromInt(n_bins)) * 0.3;
                        exp_err += p * center;
                    }
                    conf_out[i] = exp_err / denom;
                }
            }
        }

        const t1 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();
        const elapsed_ms: f64 = @as(f64, @floatFromInt(t1 - t0)) / 1.0e6;

        return .{
            .allocator = self.allocator,
            .energy_ev = interaction_e + ref_e,
            .interaction_energy_ev = interaction_e,
            .reference_energy_ev = ref_e,
            .zbl_energy_ev = zbl_e,
            .forces = forces_out,
            .confidence = conf_out,
            .n_edges = n_edges,
            .elapsed_ms = elapsed_ms,
        };
    }
};
