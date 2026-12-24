//! Pure-Zig AIMNet2 (`isayevlab/aimnet2-wb97m-d3`) MLIP engine with CPU SIMD/AMX
//! + Apple Metal GPU acceleration (persistent weights, batched command buffers),
//! Neural Charge Equilibration (NSE), short-range/long-range Coulomb electrostatics,
//! DFT-D3(BJ) dispersion with coordination-number gradients, and exact analytical
//! reverse-mode VJP forces.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const graph_mod = @import("graph.zig");
const cpu = @import("cpu_backend.zig");
const metal = @import("metal_backend.zig");
const orb = @import("orb.zig");

const bohr_angstrom: f64 = 0.5291772105638411;
const bohr_inv: f64 = 1.8897261258369282;
const hartree_ev: f64 = 27.211386024367243;
const half_hartree_ev: f64 = 13.605693012183622;
const coulomb_factor_ev_a: f64 = half_hartree_ev * bohr_angstrom; // 7.199822675975274
const inv_sqrt2: f64 = 0.7071067811865475244;
const inv_sqrt2pi: f64 = 0.3989422804014326779;

/// Exact `erf(x)` in `f64` (Abramowitz-Stegun 7.1.26? No — use libm `erf` for full precision!).
extern fn erf(x: f64) f64;

inline fn geluFwd(x: f32) f32 {
    const xd: f64 = x;
    return @floatCast(0.5 * xd * (1.0 + erf(xd * inv_sqrt2)));
}

inline fn geluBwd(x: f32, dy: f32) f32 {
    const xd: f64 = x;
    const cdf = 0.5 * (1.0 + erf(xd * inv_sqrt2));
    const pdf = inv_sqrt2pi * @exp(-0.5 * xd * xd);
    return @floatCast(@as(f64, dy) * (cdf + xd * pdf));
}

pub const EvalOptions = orb.EvalOptions;
pub const EvalResult = orb.EvalResult;

pub const Config = struct {
    cutoff: f64 = 5.0,
    nfeature: usize = 16,
    nshifts_s: usize = 16,
    ncomb_v: usize = 12,
    num_passes: usize = 3,
    coulomb_sr_rc: f64 = 4.6,
    has_d3: bool = true,
    d3_s6: f64 = 1.0,
    d3_s8: f64 = 0.3908,
    d3_a1: f64 = 0.566,
    d3_a2: f64 = 3.128,
    d3_smoothing_on: f64 = 12.0,
    d3_smoothing_off: f64 = 15.0,
};

const Linear = struct {
    in_dim: usize,
    out_dim: usize,
    weight: []f32, // [out_dim, in_dim]
    bias: []f32, // [out_dim]
    gpu_w: ?metal.Buffer = null,
    gpu_b: ?metal.Buffer = null,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, w_name: []const u8, b_name: []const u8) !Linear {
        const wi = store.get(w_name) orelse return error.MissingTensor;
        if (wi.ndim != 2) return error.ShapeMismatch;
        const w = try store.loadF32Alloc(alloc, w_name);
        errdefer alloc.free(w);
        const b = try store.loadF32Alloc(alloc, b_name);
        errdefer alloc.free(b);
        return .{
            .in_dim = wi.shape[1],
            .out_dim = wi.shape[0],
            .weight = w,
            .bias = b,
            .gpu_w = if (gpu) |g| try g.bufferFromSlice(w) else null,
            .gpu_b = if (gpu) |g| try g.bufferFromSlice(b) else null,
        };
    }

    fn deinit(self: *Linear, alloc: Allocator) void {
        if (self.gpu_w) |b| b.deinit();
        if (self.gpu_b) |b| b.deinit();
        alloc.free(self.weight);
        alloc.free(self.bias);
        self.* = undefined;
    }
};

const Mlp = struct {
    layers: []Linear,
    last_linear: bool,

    fn load(alloc: Allocator, store: *const st.Store, gpu: ?*const metal.Engine, prefix: []const u8, n_layers: usize, last_linear: bool) !Mlp {
        const layers = try alloc.alloc(Linear, n_layers);
        errdefer alloc.free(layers);
        var loaded: usize = 0;
        errdefer for (layers[0..loaded]) |*l| l.deinit(alloc);
        var wb: [160]u8 = undefined;
        var bb: [160]u8 = undefined;
        for (0..n_layers) |i| {
            const wn = try std.fmt.bufPrint(&wb, "{s}.{d}.weight", .{ prefix, i * 2 });
            const bn = try std.fmt.bufPrint(&bb, "{s}.{d}.bias", .{ prefix, i * 2 });
            layers[i] = try Linear.load(alloc, store, gpu, wn, bn);
            loaded += 1;
        }
        return .{ .layers = layers, .last_linear = last_linear };
    }

    fn deinit(self: *Mlp, alloc: Allocator) void {
        for (self.layers) |*l| l.deinit(alloc);
        alloc.free(self.layers);
        self.* = undefined;
    }
};

const MlpTape = struct {
    inputs: [][]f32, // len = n_layers (inputs[0] borrowed)
    pre_acts: [][]f32, // len = n_layers (or n_layers - 1 if last_linear)
};

const GpuMlpScratch = struct {
    in_buf: metal.ScratchBuf = .{},
    pa_bufs: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    act_bufs: [4]metal.ScratchBuf = .{ .{}, .{}, .{}, .{} },
    g_a: metal.ScratchBuf = .{},
    g_b: metal.ScratchBuf = .{},
    out_buf: metal.ScratchBuf = .{},
    fn deinit(self: *GpuMlpScratch) void {
        self.out_buf.deinit();
        self.g_b.deinit();
        self.g_a.deinit();
        for (&self.act_bufs) |*b| b.deinit();
        for (&self.pa_bufs) |*b| b.deinit();
        self.in_buf.deinit();
    }
};

pub const Aimnet2Model = struct {
    allocator: Allocator,
    cfg: Config,
    pool: *cpu.Pool,
    gpu: ?metal.Engine,
    use_gpu: bool,
    gpu_ws: ?*GpuMlpScratch,

    eta_s: f32,
    rc_s: f32,
    shifts_s: []f32, // [G]
    afv: []f32, // [64, C*G]
    conv_a_agh: []f32, // [C, G, H]
    conv_q_agh: []f32, // [1, G, H]
    atomic_shifts: []f64, // [64]

    mlps: []Mlp,
    energy_mlp: Mlp,

    // DFT-D3(BJ) tables (optional)
    d3_c6ab: []f32, // [95, 95, 5, 5]
    d3_cn_ref: []f32, // [95, 95, 5, 5]
    d3_r4r2: []f32, // [95]
    d3_rcov: []f32, // [95]

    pub fn load(allocator: Allocator, weights_path: []const u8, backend: orb.Backend) !Aimnet2Model {
        var store = try st.Store.open(allocator, weights_path);
        defer store.deinit();

        const n_passes = parseMetaUsize(&store, "num_passes", 3);
        const cfg: Config = .{
            .cutoff = parseMetaF64(&store, "cutoff", 5.0),
            .nfeature = parseMetaUsize(&store, "nfeature", 16),
            .nshifts_s = parseMetaUsize(&store, "nshifts_s", 16),
            .ncomb_v = parseMetaUsize(&store, "ncomb_v", 12),
            .num_passes = n_passes,
            .coulomb_sr_rc = if (store.get("outputs.srcoulomb.rc") != null)
                @floatCast(try store.readScalarF32("outputs.srcoulomb.rc"))
            else
                parseMetaF64(&store, "coulomb_sr_rc", 4.6),
            .has_d3 = parseMetaBool(&store, "has_d3", store.get("d3.c6ab") != null),
            .d3_s6 = parseMetaF64(&store, "d3_s6", 1.0),
            .d3_s8 = parseMetaF64(&store, "d3_s8", 0.3908),
            .d3_a1 = parseMetaF64(&store, "d3_a1", 0.566),
            .d3_a2 = parseMetaF64(&store, "d3_a2", 3.128),
            .d3_smoothing_on = parseMetaF64(&store, "d3_smoothing_on", 12.0),
            .d3_smoothing_off = parseMetaF64(&store, "d3_smoothing_off", 15.0),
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

        const gpu_ws: ?*GpuMlpScratch = if (gpu_opt != null) blk: {
            const ws = try allocator.create(GpuMlpScratch);
            ws.* = .{};
            break :blk ws;
        } else null;
        errdefer if (gpu_ws) |ws| {
            ws.deinit();
            allocator.destroy(ws);
        };

        const eta_s = try store.readScalarF32("aev.eta_s");
        const rc_s = try store.readScalarF32("aev.rc_s");
        const shifts_s = try store.loadF32Alloc(allocator, "aev.shifts_s");
        errdefer allocator.free(shifts_s);
        const afv = try store.loadF32Alloc(allocator, "afv.weight");
        errdefer allocator.free(afv);
        const conv_a_agh = try store.loadF32Alloc(allocator, "conv_a.agh");
        errdefer allocator.free(conv_a_agh);
        const conv_q_agh = try store.loadF32Alloc(allocator, "conv_q.agh");
        errdefer allocator.free(conv_q_agh);
        const atomic_shifts = try store.loadF64Alloc(allocator, "outputs.atomic_shift.shifts.weight");
        errdefer allocator.free(atomic_shifts);

        // Parse per-pass MLP depths from metadata or probe tensor names.
        const depths = try allocator.alloc(usize, n_passes);
        defer allocator.free(depths);
        if (store.getMeta("pass_depths")) |pd| {
            var it = std.mem.splitScalar(u8, pd, ',');
            var pi: usize = 0;
            while (it.next()) |tok| {
                if (pi >= n_passes) break;
                depths[pi] = std.fmt.parseInt(usize, tok, 10) catch 3;
                pi += 1;
            }
            while (pi < n_passes) : (pi += 1) depths[pi] = 3;
        } else {
            for (0..n_passes) |p| {
                var li: usize = 0;
                var kb: [64]u8 = undefined;
                while (store.get(try std.fmt.bufPrint(&kb, "mlps.{d}.{d}.weight", .{ p, li * 2 })) != null) li += 1;
                depths[p] = li;
            }
        }

        const mlps = try allocator.alloc(Mlp, n_passes);
        errdefer allocator.free(mlps);
        var loaded_m: usize = 0;
        errdefer for (mlps[0..loaded_m]) |*m| m.deinit(allocator);
        var pb: [64]u8 = undefined;
        for (0..n_passes) |p| {
            const pref = try std.fmt.bufPrint(&pb, "mlps.{d}", .{p});
            // In AIMNet2: pass 0 uses last_linear=True; passes 1..N-1 use last_linear=False (GELU on last layer!).
            mlps[p] = try Mlp.load(allocator, &store, gpu_ptr, pref, depths[p], p == 0);
            loaded_m += 1;
        }

        const e_layers = parseMetaUsize(&store, "energy_mlp_layers", 3);
        var energy_mlp = try Mlp.load(allocator, &store, gpu_ptr, "outputs.energy_mlp.mlp", e_layers, true);
        errdefer energy_mlp.deinit(allocator);

        const d3_c6ab = if (cfg.has_d3) try store.loadF32Alloc(allocator, "d3.c6ab") else try allocator.alloc(f32, 0);
        errdefer allocator.free(d3_c6ab);
        const d3_cn_ref = if (cfg.has_d3) try store.loadF32Alloc(allocator, "d3.cn_ref") else try allocator.alloc(f32, 0);
        errdefer allocator.free(d3_cn_ref);
        const d3_r4r2 = if (cfg.has_d3) try store.loadF32Alloc(allocator, "d3.r4r2") else try allocator.alloc(f32, 0);
        errdefer allocator.free(d3_r4r2);
        const d3_rcov = if (cfg.has_d3) try store.loadF32Alloc(allocator, "d3.rcov") else try allocator.alloc(f32, 0);
        errdefer allocator.free(d3_rcov);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .pool = pool,
            .gpu = gpu_opt,
            .use_gpu = (gpu_opt != null),
            .gpu_ws = gpu_ws,
            .eta_s = eta_s,
            .rc_s = rc_s,
            .shifts_s = shifts_s,
            .afv = afv,
            .conv_a_agh = conv_a_agh,
            .conv_q_agh = conv_q_agh,
            .atomic_shifts = atomic_shifts,
            .mlps = mlps,
            .energy_mlp = energy_mlp,
            .d3_c6ab = d3_c6ab,
            .d3_cn_ref = d3_cn_ref,
            .d3_r4r2 = d3_r4r2,
            .d3_rcov = d3_rcov,
        };
    }

    pub fn deinit(self: *Aimnet2Model) void {
        self.allocator.free(self.d3_rcov);
        self.allocator.free(self.d3_r4r2);
        self.allocator.free(self.d3_cn_ref);
        self.allocator.free(self.d3_c6ab);
        self.energy_mlp.deinit(self.allocator);
        for (self.mlps) |*m| m.deinit(self.allocator);
        self.allocator.free(self.mlps);
        self.allocator.free(self.atomic_shifts);
        self.allocator.free(self.conv_q_agh);
        self.allocator.free(self.conv_a_agh);
        self.allocator.free(self.afv);
        self.allocator.free(self.shifts_s);
        if (self.gpu_ws) |ws| {
            ws.deinit();
            self.allocator.destroy(ws);
        }
        if (self.gpu) |*g| g.deinit();
        self.pool.destroy();
        self.* = undefined;
    }

    pub fn backendName(self: *const Aimnet2Model) []const u8 {
        if (self.use_gpu) {
            if (self.gpu) |*g| return g.name();
        }
        return "CPU (SIMD/AMX)";
    }

    fn runMlpFwd(
        self: *const Aimnet2Model,
        arena: Allocator,
        mlp: *const Mlp,
        input: []const f32,
        rows: usize,
        out: []f32,
        save_tape: bool,
    ) !MlpTape {
        const n_l = mlp.layers.len;
        const n_acts = if (mlp.last_linear) n_l - 1 else n_l;

        // Batched Metal GPU execution for sufficiently large batches (single command buffer, persistent weights & scratch).
        if (self.use_gpu and self.gpu_ws != null and rows >= 64) {
            const g = &self.gpu.?;
            const ws = self.gpu_ws.?;
            const pool_tok = metal.AutoreleasePool.push();
            defer pool_tok.pop();

            const bx = try ws.in_buf.uploadF32(g, input);
            const cb = try g.commandBuffer();
            const enc = try cb.encoder();

            var pre_bufs: [4]metal.Buffer = undefined;
            var act_bufs: [4]metal.Buffer = undefined;
            var cur = bx;
            for (mlp.layers, 0..) |*l, i| {
                const len = rows * l.out_dim;
                const apply_gelu = !(mlp.last_linear and i == n_l - 1);
                if (apply_gelu) {
                    const b_pre = try ws.pa_bufs[i].ensureF32(g, len);
                    pre_bufs[i] = b_pre;
                    g.encodeGemm(enc, cur, l.gpu_w.?, l.gpu_b.?, b_pre, rows, l.out_dim, l.in_dim, true, false);
                    const b_act = if (i == n_l - 1) try ws.out_buf.ensureF32(g, len) else try ws.act_bufs[i].ensureF32(g, len);
                    act_bufs[i] = b_act;
                    g.encodeGeluFwd(enc, b_pre, b_act, len);
                    cur = b_act;
                } else {
                    const b_out = try ws.out_buf.ensureF32(g, len);
                    g.encodeGemm(enc, cur, l.gpu_w.?, l.gpu_b.?, b_out, rows, l.out_dim, l.in_dim, true, false);
                    cur = b_out;
                }
            }
            enc.end();
            cb.commit();
            try cb.wait();

            @memcpy(out, cur.slice(f32)[0..out.len]);
            if (!save_tape) return .{ .inputs = &.{}, .pre_acts = &.{} };

            const inputs = try arena.alloc([]f32, n_l);
            const pre_acts = try arena.alloc([]f32, n_acts);
            inputs[0] = @constCast(input);
            for (0..n_acts) |i| {
                const len = rows * mlp.layers[i].out_dim;
                const p_copy = try arena.alloc(f32, len);
                @memcpy(p_copy, pre_bufs[i].slice(f32)[0..len]);
                pre_acts[i] = p_copy;
                if (i + 1 < n_l) {
                    const a_copy = try arena.alloc(f32, len);
                    @memcpy(a_copy, act_bufs[i].slice(f32)[0..len]);
                    inputs[i + 1] = a_copy;
                }
            }
            return .{ .inputs = inputs, .pre_acts = pre_acts };
        }

        // CPU path (Accelerate AMX / SIMD)
        var inputs: [][]f32 = &.{};
        var pre_acts: [][]f32 = &.{};
        if (save_tape) {
            inputs = try arena.alloc([]f32, n_l);
            pre_acts = try arena.alloc([]f32, n_acts);
            inputs[0] = @constCast(input);
        }
        var cur: []const f32 = input;
        for (mlp.layers, 0..) |*l, i| {
            const len = rows * l.out_dim;
            const apply_gelu = !(mlp.last_linear and i == n_l - 1);
            const is_last = (i == n_l - 1);
            const pre = if (is_last and !apply_gelu) out else try arena.alloc(f32, len);
            cpu.linear(self.pool, cur, l.weight, l.bias, pre, rows, l.out_dim, l.in_dim, true, 0.0, false);
            if (apply_gelu) {
                if (save_tape) pre_acts[i] = pre;
                const dst = if (is_last) out else try arena.alloc(f32, len);
                for (0..len) |j| dst[j] = geluFwd(pre[j]);
                if (save_tape and !is_last) inputs[i + 1] = dst;
                cur = dst;
            } else {
                cur = pre;
            }
        }
        return .{ .inputs = inputs, .pre_acts = pre_acts };
    }

    fn runMlpBwd(
        self: *const Aimnet2Model,
        arena: Allocator,
        mlp: *const Mlp,
        tape: *const MlpTape,
        dy: []const f32,
        dx_out: []f32,
        rows: usize,
    ) !void {
        const n_l = mlp.layers.len;

        if (self.use_gpu and self.gpu_ws != null and rows >= 64) {
            const g = &self.gpu.?;
            const ws = self.gpu_ws.?;
            const pool_tok = metal.AutoreleasePool.push();
            defer pool_tok.pop();

            // Pre-size ping-pong buffers before encoding so Metal never frees an in-flight buffer.
            var max_dim: usize = 1;
            for (mlp.layers) |*l| max_dim = @max(max_dim, @max(l.in_dim, l.out_dim));
            _ = try ws.g_a.ensureF32(g, rows * max_dim);
            _ = try ws.g_b.ensureF32(g, rows * max_dim);
            var grad_cur = try ws.g_a.uploadF32(g, dy);
            var ping: bool = false; // false -> next writes g_b, true -> next writes g_a
            const cb = try g.commandBuffer();
            const enc = try cb.encoder();

            var li: usize = n_l;
            while (li > 0) {
                li -= 1;
                const l = &mlp.layers[li];
                const apply_gelu = !(mlp.last_linear and li == n_l - 1);
                if (apply_gelu) {
                    const b_pa = try ws.pa_bufs[li].uploadF32(g, tape.pre_acts[li]);
                    const b_gp = if (ping) try ws.g_a.ensureF32(g, rows * l.out_dim) else try ws.g_b.ensureF32(g, rows * l.out_dim);
                    ping = !ping;
                    g.encodeGeluBwd(enc, b_pa, grad_cur, b_gp, rows * l.out_dim);
                    grad_cur = b_gp;
                }
                const dst = if (li == 0)
                    try ws.out_buf.ensureF32(g, rows * l.in_dim)
                else if (ping)
                    try ws.g_a.ensureF32(g, rows * l.in_dim)
                else
                    try ws.g_b.ensureF32(g, rows * l.in_dim);
                if (li != 0) ping = !ping;
                g.encodeGemm(enc, grad_cur, l.gpu_w.?, null, dst, rows, l.in_dim, l.out_dim, false, false);
                grad_cur = dst;
            }
            enc.end();
            cb.commit();
            try cb.wait();
            @memcpy(dx_out, grad_cur.slice(f32)[0..dx_out.len]);
            return;
        }

        // CPU path
        var cur_g: []const f32 = dy;
        var li: usize = n_l;
        while (li > 0) {
            li -= 1;
            const l = &mlp.layers[li];
            const apply_gelu = !(mlp.last_linear and li == n_l - 1);
            if (apply_gelu) {
                const gp = try arena.alloc(f32, rows * l.out_dim);
                const pa = tape.pre_acts[li];
                for (0..gp.len) |j| gp[j] = geluBwd(pa[j], cur_g[j]);
                cur_g = gp;
            }
            const dst = if (li == 0) dx_out else try arena.alloc(f32, rows * l.in_dim);
            cpu.linear(self.pool, cur_g, l.weight, null, dst, rows, l.in_dim, l.out_dim, false, 0.0, false);
            cur_g = dst;
        }
    }

    pub fn eval(
        self: *const Aimnet2Model,
        atomic_numbers: []const u8,
        coords: []const f32,
        opts: EvalOptions,
    ) !EvalResult {
        var timer_io: std.Io.Threaded = .init_single_threaded;
        const t0 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();

        const N = atomic_numbers.len;
        if (coords.len != N * 3) return error.ShapeMismatch;

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const C = self.cfg.nfeature; // 16
        const G = self.cfg.nshifts_s; // 16
        const H = self.cfg.ncomb_v; // 12
        const CG = C * G; // 256
        const CH = C * H; // 192
        const conv_a_dim = CG + CH; // 448
        const conv_q_dim = G + H; // 28
        const need_vjp = opts.compute_forces;

        // Build neighbor graph (all pairs within rc_s = 5.0 Å, non-PBC or PBC)
        const nbr = try graph_mod.buildNeighborGraph(arena, coords, N, .{
            .radius = self.cfg.cutoff,
            .max_num_neighbors = 512,
            .pbc = opts.pbc,
            .cell = opts.cell,
        });
        const E = nbr.n_edges;

        // 1. AEV: gs[E, G], gv[E, G, 3], plus cached derivatives for VJP
        const gs = try arena.alloc(f32, E * G);
        const gv = try arena.alloc(f32, E * G * 3);
        const u_vec = try arena.alloc(f32, E * 3);
        const fc_arr = try arena.alloc(f32, E);
        const dfc_dd: []f32 = if (need_vjp) try arena.alloc(f32, E) else &.{};
        const gauss_arr: []f32 = if (need_vjp) try arena.alloc(f32, E * G) else &.{};
        const pi_over_rc = std.math.pi / self.rc_s;

        for (0..E) |e| {
            const d = nbr.distances[e];
            const vx = nbr.vectors[e * 3 + 0];
            const vy = nbr.vectors[e * 3 + 1];
            const vz = nbr.vectors[e * 3 + 2];
            const inv_d: f32 = if (d > 1.0e-12) 1.0 / d else 0.0;
            const ux = vx * inv_d;
            const uy = vy * inv_d;
            const uz = vz * inv_d;
            u_vec[e * 3 + 0] = ux;
            u_vec[e * 3 + 1] = uy;
            u_vec[e * 3 + 2] = uz;

            const dc = std.math.clamp(d, 1.0e-6, self.rc_s);
            const fc = 0.5 * (@cos(dc * pi_over_rc) + 1.0);
            fc_arr[e] = fc;
            if (need_vjp) {
                dfc_dd[e] = if (d > 1.0e-6 and d < self.rc_s) -0.5 * pi_over_rc * @sin(d * pi_over_rc) else 0.0;
            }
            for (0..G) |g_i| {
                const diff = d - self.shifts_s[g_i];
                const gval = @exp(-self.eta_s * diff * diff);
                const gsv = gval * fc;
                if (need_vjp) gauss_arr[e * G + g_i] = gval;
                gs[e * G + g_i] = gsv;
                const go = (e * G + g_i) * 3;
                gv[go + 0] = gsv * ux;
                gv[go + 1] = gsv * uy;
                gv[go + 2] = gsv * uz;
            }
        }

        // 2. Initial atom features a_0 [N, C*G]
        const n_passes = self.mlps.len;
        const a_hist = try arena.alloc([]f32, n_passes);
        const q_hist = try arena.alloc([]f32, n_passes); // q_hist[p] is q BEFORE pass p (0 is after pass 0)
        const f_u_hist = try arena.alloc([]f32, n_passes);
        const dq_hist = try arena.alloc(f32, n_passes);
        const fsum_hist = try arena.alloc(f32, n_passes);
        const mlp_tapes = try arena.alloc(MlpTape, n_passes);
        const mlp_outs = try arena.alloc([]f32, n_passes);
        const avf_v_a_hist = try arena.alloc([]f32, n_passes);
        const avf_v_q_hist = try arena.alloc([]f32, n_passes);
        const pv_a_hist = try arena.alloc([]f32, n_passes);
        const pv_q_hist = try arena.alloc([]f32, n_passes);

        a_hist[0] = try arena.alloc(f32, N * CG);
        for (0..N) |i| {
            const z: usize = @min(atomic_numbers[i], 63);
            @memcpy(a_hist[0][i * CG ..][0..CG], self.afv[z * CG ..][0..CG]);
        }

        const Q_total: f32 = opts.total_charge;
        var q_cur = try arena.alloc(f32, N);
        @memset(q_cur, 0.0);
        var a_cur = a_hist[0];
        var aim_vec: []f32 = &.{};

        for (0..n_passes) |p| {
            const avf_a = try arena.alloc(f32, N * conv_a_dim);
            const avf_v_a = try arena.alloc(f32, N * CG * 3);
            const pv_a = try arena.alloc(f32, N * CH * 3);
            convSvFwd(N, E, C, G, H, true, nbr.senders, nbr.receivers, a_cur, gs, gv, self.conv_a_agh, avf_v_a, pv_a, avf_a);
            avf_v_a_hist[p] = avf_v_a;
            pv_a_hist[p] = pv_a;

            const in_dim = if (p == 0) (CG + conv_a_dim) else (CG + conv_a_dim + 1 + conv_q_dim);
            const mlp_in = try arena.alloc(f32, N * in_dim);
            if (p == 0) {
                for (0..N) |i| {
                    @memcpy(mlp_in[i * in_dim ..][0..CG], a_cur[i * CG ..][0..CG]);
                    @memcpy(mlp_in[i * in_dim + CG ..][0..conv_a_dim], avf_a[i * conv_a_dim ..][0..conv_a_dim]);
                }
            } else {
                const avf_q = try arena.alloc(f32, N * conv_q_dim);
                const avf_v_q = try arena.alloc(f32, N * G * 3);
                const pv_q = try arena.alloc(f32, N * H * 3);
                convSvFwd(N, E, 1, G, H, false, nbr.senders, nbr.receivers, q_cur, gs, gv, self.conv_q_agh, avf_v_q, pv_q, avf_q);
                avf_v_q_hist[p] = avf_v_q;
                pv_q_hist[p] = pv_q;
                for (0..N) |i| {
                    const dst = mlp_in[i * in_dim ..];
                    @memcpy(dst[0..CG], a_cur[i * CG ..][0..CG]);
                    @memcpy(dst[CG .. CG + conv_a_dim], avf_a[i * conv_a_dim ..][0..conv_a_dim]);
                    dst[CG + conv_a_dim] = q_cur[i];
                    @memcpy(dst[CG + conv_a_dim + 1 ..][0..conv_q_dim], avf_q[i * conv_q_dim ..][0..conv_q_dim]);
                }
            }

            const out_dim = self.mlps[p].layers[self.mlps[p].layers.len - 1].out_dim;
            const m_out = try arena.alloc(f32, N * out_dim);
            mlp_tapes[p] = try self.runMlpFwd(arena, &self.mlps[p], mlp_in, N, m_out, need_vjp);
            mlp_outs[p] = m_out;

            if (p < n_passes - 1) {
                const q_next = try arena.alloc(f32, N);
                const f_raw = try arena.alloc(f32, N);
                var q_sum: f64 = 0.0;
                var f_sum: f64 = 0.0;
                for (0..N) |i| {
                    const dq_i = m_out[i * out_dim + 0];
                    const f_i = m_out[i * out_dim + 1];
                    f_raw[i] = f_i;
                    const qp = if (p == 0) dq_i else (q_cur[i] + dq_i);
                    q_next[i] = qp;
                    q_sum += qp;
                    f_sum += @as(f64, f_i) * @as(f64, f_i);
                }
                const f_sum_eps: f32 = @floatCast(f_sum + 1.0e-6);
                const dQ: f32 = @floatCast(@as(f64, Q_total) - q_sum);
                dq_hist[p] = dQ;
                fsum_hist[p] = f_sum_eps;
                f_u_hist[p] = f_raw;
                for (0..N) |i| {
                    const w = (f_raw[i] * f_raw[i]) / f_sum_eps;
                    q_next[i] += w * dQ;
                }
                q_hist[p] = q_next;
                q_cur = q_next;

                const a_next = try arena.alloc(f32, N * CG);
                for (0..N) |i| {
                    for (0..CG) |k| a_next[i * CG + k] = a_cur[i * CG + k] + m_out[i * out_dim + 2 + k];
                }
                a_hist[p + 1] = a_next;
                a_cur = a_next;
            } else {
                aim_vec = m_out;
            }
        }

        // 3. Output energy_mlp + atomic_shift (f64)
        const e_atoms = try arena.alloc(f32, N);
        const e_tape = try self.runMlpFwd(arena, &self.energy_mlp, aim_vec, N, e_atoms, need_vjp);
        var e_nn: f64 = 0.0;
        var e_ref: f64 = 0.0;
        for (0..N) |i| {
            e_nn += e_atoms[i];
            const z: usize = @min(atomic_numbers[i], 63);
            e_ref += self.atomic_shifts[z];
        }

        // 4. Short-range Coulomb subtraction (rc = 4.6, exp envelope) + full simple LR Coulomb addition
        var forces_out: []f32 = &.{};
        if (opts.compute_forces) {
            forces_out = try self.allocator.alloc(f32, N * 3);
            errdefer self.allocator.free(forces_out);
            @memset(forces_out, 0.0);
        }

        const g_q = try arena.alloc(f32, N);
        @memset(g_q, 0.0);

        // Subtract SR Coulomb on neighbor edges
        var e_sr: f64 = 0.0;
        const rc_sr: f64 = self.cfg.coulomb_sr_rc;
        const exp_m1: f64 = @exp(-1.0);
        for (0..E) |e| {
            const s = nbr.senders[e];
            const t = nbr.receivers[e];
            const d: f64 = nbr.distances[e];
            if (d <= 1.0e-12) continue;
            const r_ratio = d / rc_sr;
            const u_cl = std.math.clamp(r_ratio, 0.0, 1.0 - 1.0e-6);
            const one_m_u2 = 1.0 - u_cl * u_cl;
            const fc = @exp(-1.0 / one_m_u2) / exp_m1;
            const qi: f64 = q_cur[s];
            const qj: f64 = q_cur[t];
            const term = fc * qi * qj / d;
            e_sr += term;
            if (need_vjp) {
                const factor = -coulomb_factor_ev_a; // subtracted from energy!
                // dE/dq_s += factor * fc * qj / d, dE/dq_t += factor * fc * qi / d
                g_q[s] += @floatCast(factor * fc * qj / d);
                g_q[t] += @floatCast(factor * fc * qi / d);
                const dfc_dd_sr = if (r_ratio > 0.0 and r_ratio < 1.0 - 1.0e-6)
                    fc * (-2.0 * u_cl / (one_m_u2 * one_m_u2 * rc_sr))
                else
                    0.0;
                const dE_dd = factor * qi * qj * (dfc_dd_sr / d - fc / (d * d));
                // v[e] = r[t] - r[s] -> F[s] += dE/dd * u, F[t] -= dE/dd * u
                const ux: f64 = u_vec[e * 3 + 0];
                const uy: f64 = u_vec[e * 3 + 1];
                const uz: f64 = u_vec[e * 3 + 2];
                forces_out[s * 3 + 0] += @floatCast(dE_dd * ux);
                forces_out[s * 3 + 1] += @floatCast(dE_dd * uy);
                forces_out[s * 3 + 2] += @floatCast(dE_dd * uz);
                forces_out[t * 3 + 0] -= @floatCast(dE_dd * ux);
                forces_out[t * 3 + 1] -= @floatCast(dE_dd * uy);
                forces_out[t * 3 + 2] -= @floatCast(dE_dd * uz);
            }
        }
        e_sr *= coulomb_factor_ev_a;

        // Add full pairwise LR Coulomb (simple method, all i != j)
        var e_lr: f64 = 0.0;
        for (0..N) |i| {
            const qi: f64 = q_cur[i];
            const xi: f64 = coords[i * 3 + 0];
            const yi: f64 = coords[i * 3 + 1];
            const zi: f64 = coords[i * 3 + 2];
            for (i + 1..N) |j| {
                const dx = @as(f64, coords[j * 3 + 0]) - xi;
                const dy = @as(f64, coords[j * 3 + 1]) - yi;
                const dz = @as(f64, coords[j * 3 + 2]) - zi;
                const d = @sqrt(dx * dx + dy * dy + dz * dz);
                if (d <= 1.0e-12) continue;
                const qj: f64 = q_cur[j];
                // Factor 2 because we loop i < j and original sums all (i != j)
                const pair_c = 2.0 * coulomb_factor_ev_a;
                e_lr += pair_c * qi * qj / d;
                if (need_vjp) {
                    g_q[i] += @floatCast(pair_c * qj / d);
                    g_q[j] += @floatCast(pair_c * qi / d);
                    const dE_dd = -pair_c * qi * qj / (d * d);
                    const inv_d = 1.0 / d;
                    forces_out[i * 3 + 0] += @floatCast(dE_dd * dx * inv_d);
                    forces_out[i * 3 + 1] += @floatCast(dE_dd * dy * inv_d);
                    forces_out[i * 3 + 2] += @floatCast(dE_dd * dz * inv_d);
                    forces_out[j * 3 + 0] -= @floatCast(dE_dd * dx * inv_d);
                    forces_out[j * 3 + 1] -= @floatCast(dE_dd * dy * inv_d);
                    forces_out[j * 3 + 2] -= @floatCast(dE_dd * dz * inv_d);
                }
            }
        }

        // 5. DFT-D3(BJ) dispersion + analytical CN-gradient forces
        var e_d3: f64 = 0.0;
        if (self.cfg.has_d3 and self.d3_c6ab.len > 0) {
            e_d3 = self.computeDftD3(arena, atomic_numbers, coords, if (need_vjp) forces_out else null) catch 0.0;
        }

        // 6. Reverse-mode VJP through energy_mlp -> passes N-1..0 -> ConvSV -> AEV -> coords
        if (need_vjp and E > 0) {
            const g_e_atoms = try arena.alloc(f32, N);
            @memset(g_e_atoms, 1.0);
            const aim_dim = self.mlps[n_passes - 1].layers[self.mlps[n_passes - 1].layers.len - 1].out_dim;
            const g_aim = try arena.alloc(f32, N * aim_dim);
            try self.runMlpBwd(arena, &self.energy_mlp, &e_tape, g_e_atoms, g_aim, N);

            const g_a = try arena.alloc(f32, N * CG);
            @memset(g_a, 0.0);
            const g_gs = try arena.alloc(f32, E * G);
            @memset(g_gs, 0.0);
            const g_gv = try arena.alloc(f32, E * G * 3);
            @memset(g_gv, 0.0);

            var p_idx: usize = n_passes;
            while (p_idx > 0) {
                p_idx -= 1;
                const mlp = &self.mlps[p_idx];
                const out_dim = mlp.layers[mlp.layers.len - 1].out_dim;
                const in_dim = mlp.layers[0].in_dim;
                var g_out: []f32 = undefined;

                if (p_idx == n_passes - 1) {
                    g_out = g_aim;
                } else {
                    g_out = try arena.alloc(f32, N * out_dim);
                    @memset(g_out, 0.0);
                    // Backprop NSE charge equilibration
                    const f_raw = f_u_hist[p_idx];
                    const f_sum_eps = fsum_hist[p_idx];
                    const dQ = dq_hist[p_idx];
                    var dot_gw: f64 = 0.0;
                    for (0..N) |i| {
                        const w = (f_raw[i] * f_raw[i]) / f_sum_eps;
                        dot_gw += @as(f64, g_q[i]) * w;
                    }
                    for (0..N) |i| {
                        const dg = @as(f64, g_q[i]) - dot_gw;
                        g_out[i * out_dim + 0] = @floatCast(dg);
                        g_out[i * out_dim + 1] = @floatCast(2.0 * f_raw[i] * (dQ / f_sum_eps) * dg);
                        g_q[i] = if (p_idx == 0) 0.0 else @floatCast(dg);
                    }
                    // Residual on a: a_next = a_cur + delta_a
                    for (0..N) |i| {
                        for (0..CG) |k| g_out[i * out_dim + 2 + k] = g_a[i * CG + k];
                    }
                }

                const g_in = try arena.alloc(f32, N * in_dim);
                try self.runMlpBwd(arena, mlp, &mlp_tapes[p_idx], g_out, g_in, N);

                // Split g_in -> g_a_i, g_conv_a, [g_q_i, g_conv_q]
                for (0..N) |i| {
                    for (0..CG) |k| g_a[i * CG + k] += g_in[i * in_dim + k];
                }
                const g_conv_a = try arena.alloc(f32, N * conv_a_dim);
                for (0..N) |i| {
                    @memcpy(g_conv_a[i * conv_a_dim ..][0..conv_a_dim], g_in[i * in_dim + CG ..][0..conv_a_dim]);
                }
                convSvBwd(
                    N,
                    E,
                    C,
                    G,
                    H,
                    true,
                    nbr.senders,
                    nbr.receivers,
                    a_hist[p_idx],
                    gs,
                    gv,
                    self.conv_a_agh,
                    pv_a_hist[p_idx],
                    g_conv_a,
                    g_a,
                    g_gs,
                    g_gv,
                );

                if (p_idx > 0) {
                    const g_conv_q = try arena.alloc(f32, N * conv_q_dim);
                    for (0..N) |i| {
                        g_q[i] += g_in[i * in_dim + CG + conv_a_dim];
                        @memcpy(g_conv_q[i * conv_q_dim ..][0..conv_q_dim], g_in[i * in_dim + CG + conv_a_dim + 1 ..][0..conv_q_dim]);
                    }
                    convSvBwd(
                        N,
                        E,
                        1,
                        G,
                        H,
                        false,
                        nbr.senders,
                        nbr.receivers,
                        q_hist[p_idx - 1],
                        gs,
                        gv,
                        self.conv_q_agh,
                        pv_q_hist[p_idx],
                        g_conv_q,
                        g_q,
                        g_gs,
                        g_gv,
                    );
                }
            }

            // Backprop AEV (g_gs, g_gv -> d_ij, r_ij -> F[s] += dE/dv, F[t] -= dE/dv)
            for (0..E) |e| {
                const d = nbr.distances[e];
                if (d <= 1.0e-12) continue;
                const inv_d = 1.0 / d;
                const ux = u_vec[e * 3 + 0];
                const uy = u_vec[e * 3 + 1];
                const uz = u_vec[e * 3 + 2];
                const fc = fc_arr[e];
                const dfc = dfc_dd[e];
                var d_dist: f32 = 0.0;
                var du: [3]f32 = .{ 0.0, 0.0, 0.0 };
                for (0..G) |g_i| {
                    const gsv = gs[e * G + g_i];
                    const go = (e * G + g_i) * 3;
                    const gvx = g_gv[go + 0];
                    const gvy = g_gv[go + 1];
                    const gvz = g_gv[go + 2];
                    const g_gsv = g_gs[e * G + g_i] + gvx * ux + gvy * uy + gvz * uz;
                    du[0] += gvx * gsv;
                    du[1] += gvy * gsv;
                    du[2] += gvz * gsv;
                    const gval = gauss_arr[e * G + g_i];
                    const diff = d - self.shifts_s[g_i];
                    const dg_dd = gval * (-2.0 * self.eta_s * diff);
                    d_dist += g_gsv * (dg_dd * fc + gval * dfc);
                }
                const dot_du_u = du[0] * ux + du[1] * uy + du[2] * uz;
                const dvx = (du[0] - dot_du_u * ux) * inv_d + d_dist * ux;
                const dvy = (du[1] - dot_du_u * uy) * inv_d + d_dist * uy;
                const dvz = (du[2] - dot_du_u * uz) * inv_d + d_dist * uz;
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

        const t1 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();
        const total_int = e_nn + (e_lr - e_sr) + e_d3;
        return .{
            .allocator = self.allocator,
            .energy_ev = total_int + e_ref,
            .interaction_energy_ev = total_int,
            .reference_energy_ev = e_ref,
            .zbl_energy_ev = e_d3,
            .forces = forces_out,
            .confidence = &.{},
            .n_edges = E,
            .elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1.0e6,
        };
    }

    fn computeDftD3(
        self: *const Aimnet2Model,
        arena: Allocator,
        atomic_numbers: []const u8,
        coords: []const f32,
        forces_out: ?[]f32,
    ) !f64 {
        const N = atomic_numbers.len;
        const r_on = self.cfg.d3_smoothing_on * bohr_inv;
        const r_off = self.cfg.d3_smoothing_off * bohr_inv;
        const s6 = self.cfg.d3_s6;
        const s8 = self.cfg.d3_s8;
        const a1 = self.cfg.d3_a1;
        const a2 = self.cfg.d3_a2;

        // 1. Coordination numbers CN[i]
        const cn = try arena.alloc(f64, N);
        @memset(cn, 0.0);
        for (0..N) |i| {
            const zi: usize = @min(atomic_numbers[i], 94);
            const rcov_i: f64 = self.d3_rcov[zi];
            const xi: f64 = coords[i * 3 + 0];
            const yi: f64 = coords[i * 3 + 1];
            const zi_c: f64 = coords[i * 3 + 2];
            for (i + 1..N) |j| {
                const zj: usize = @min(atomic_numbers[j], 94);
                const dx = @as(f64, coords[j * 3 + 0]) - xi;
                const dy = @as(f64, coords[j * 3 + 1]) - yi;
                const dz = @as(f64, coords[j * 3 + 2]) - zi_c;
                const d_a = @sqrt(dx * dx + dy * dy + dz * dz);
                const d_b = @max(d_a, 1.0e-12) * bohr_inv;
                const rcov_j: f64 = self.d3_rcov[zj];
                const arg = 16.0 * ((rcov_i + rcov_j) / d_b - 1.0);
                const val = 1.0 / (1.0 + @exp(-arg));
                cn[i] += val;
                cn[j] += val;
            }
        }

        // 2. Pairwise dispersion energy and dE/dCN + direct distance forces
        const g_cn: []f64 = if (forces_out != null) try arena.alloc(f64, N) else &.{};
        if (forces_out != null) @memset(g_cn, 0.0);

        var e_sum: f64 = 0.0;
        for (0..N) |i| {
            const zi: usize = @min(atomic_numbers[i], 94);
            const r4r2_i: f64 = self.d3_r4r2[zi];
            const xi: f64 = coords[i * 3 + 0];
            const yi: f64 = coords[i * 3 + 1];
            const zi_c: f64 = coords[i * 3 + 2];
            for (i + 1..N) |j| {
                const zj: usize = @min(atomic_numbers[j], 94);
                const dx = @as(f64, coords[j * 3 + 0]) - xi;
                const dy = @as(f64, coords[j * 3 + 1]) - yi;
                const dz = @as(f64, coords[j * 3 + 2]) - zi_c;
                const d_a = @sqrt(dx * dx + dy * dy + dz * dz);
                if (d_a <= 1.0e-12) continue;
                const d_b = d_a * bohr_inv;
                if (r_off > r_on and d_b >= r_off) continue;

                // C6 interpolation over (5, 5) grid
                const base_ij = (zi * 95 + zj) * 25;
                const base_ji = (zj * 95 + zi) * 25;
                var exp_args: [25]f64 = undefined;
                var valid: [25]bool = undefined;
                var max_exp: f64 = -std.math.inf(f64);
                for (0..5) |a| {
                    for (0..5) |b| {
                        const idx = a * 5 + b;
                        const c6r: f64 = self.d3_c6ab[base_ij + idx];
                        if (c6r != 0.0) {
                            valid[idx] = true;
                            const cni_r: f64 = self.d3_cn_ref[base_ij + idx];
                            const cnj_r: f64 = self.d3_cn_ref[base_ji + b * 5 + a];
                            const di = cn[i] - cni_r;
                            const dj = cn[j] - cnj_r;
                            const ea = -4.0 * (di * di + dj * dj);
                            exp_args[idx] = ea;
                            if (ea > max_exp) max_exp = ea;
                        } else {
                            valid[idx] = false;
                            exp_args[idx] = 0.0;
                        }
                    }
                }
                var w_sum: f64 = 0.0;
                var c6_wsum: f64 = 0.0;
                var ws: [25]f64 = undefined;
                if (std.math.isFinite(max_exp)) {
                    for (0..25) |idx| {
                        if (valid[idx] and (exp_args[idx] - max_exp) >= -12.0) {
                            const w = @exp(exp_args[idx] - max_exp);
                            ws[idx] = w;
                            w_sum += w;
                            c6_wsum += @as(f64, self.d3_c6ab[base_ij + idx]) * w;
                        } else {
                            ws[idx] = 0.0;
                        }
                    }
                }
                const c6ij = if (w_sum > 1.0e-12) c6_wsum / w_sum else 0.0;

                const r4r2_j: f64 = self.d3_r4r2[zj];
                const r4r2_ij = 3.0 * r4r2_i * r4r2_j;
                const r0ij = a1 * @sqrt(r4r2_ij) + a2;
                const d2 = d_b * d_b;
                const d4 = d2 * d2;
                const d6 = d4 * d2;
                const d8 = d4 * d4;
                const r02 = r0ij * r0ij;
                const r04 = r02 * r02;
                const r06 = r04 * r02;
                const r08 = r04 * r04;
                const denom6 = d6 + r06;
                const denom8 = d8 + r08;
                const damp = s6 / denom6 + s8 * r4r2_ij / denom8;

                var sw: f64 = 1.0;
                var dsw_ddb: f64 = 0.0;
                if (r_off > r_on and d_b > r_on) {
                    const inv_w = 1.0 / (r_off - r_on);
                    const t = std.math.clamp((d_b - r_on) * inv_w, 0.0, 1.0);
                    const t2 = t * t;
                    const t3 = t2 * t;
                    const t4 = t3 * t;
                    const t5 = t4 * t;
                    sw = 1.0 - (10.0 * t3 - 15.0 * t4 + 6.0 * t5);
                    dsw_ddb = -(30.0 * t2 - 60.0 * t3 + 30.0 * t4) * inv_w;
                }

                // Pairwise sum (i < j): 2 * half_Hartree = Hartree!
                const e_pair = -hartree_ev * c6ij * damp * sw;
                e_sum += e_pair;

                if (forces_out) |fout| {
                    const ddamp_ddb = -s6 * (6.0 * d4 * d_b) / (denom6 * denom6) -
                        s8 * r4r2_ij * (8.0 * d4 * d2 * d_b) / (denom8 * denom8);
                    const dE_dda = -hartree_ev * c6ij * (ddamp_ddb * sw + damp * dsw_ddb) * bohr_inv;
                    const inv_d = 1.0 / d_a;
                    fout[i * 3 + 0] += @floatCast(dE_dda * dx * inv_d);
                    fout[i * 3 + 1] += @floatCast(dE_dda * dy * inv_d);
                    fout[i * 3 + 2] += @floatCast(dE_dda * dz * inv_d);
                    fout[j * 3 + 0] -= @floatCast(dE_dda * dx * inv_d);
                    fout[j * 3 + 1] -= @floatCast(dE_dda * dy * inv_d);
                    fout[j * 3 + 2] -= @floatCast(dE_dda * dz * inv_d);

                    if (w_sum > 1.0e-12) {
                        const dE_dc6 = -hartree_ev * damp * sw;
                        var dc6_dcni: f64 = 0.0;
                        var dc6_dcnj: f64 = 0.0;
                        for (0..5) |a| {
                            for (0..5) |b| {
                                const idx = a * 5 + b;
                                const w = ws[idx];
                                if (w == 0.0) continue;
                                const c6r: f64 = self.d3_c6ab[base_ij + idx];
                                const cni_r: f64 = self.d3_cn_ref[base_ij + idx];
                                const cnj_r: f64 = self.d3_cn_ref[base_ji + b * 5 + a];
                                const factor_w = (c6r - c6ij) * w / w_sum;
                                dc6_dcni += factor_w * (-8.0 * (cn[i] - cni_r));
                                dc6_dcnj += factor_w * (-8.0 * (cn[j] - cnj_r));
                            }
                        }
                        g_cn[i] += dE_dc6 * dc6_dcni;
                        g_cn[j] += dE_dc6 * dc6_dcnj;
                    }
                }
            }
        }

        // 3. Backprop g_cn -> coords
        if (forces_out) |fout| {
            for (0..N) |i| {
                const zi: usize = @min(atomic_numbers[i], 94);
                const rcov_i: f64 = self.d3_rcov[zi];
                const xi: f64 = coords[i * 3 + 0];
                const yi: f64 = coords[i * 3 + 1];
                const zi_c: f64 = coords[i * 3 + 2];
                for (i + 1..N) |j| {
                    const zj: usize = @min(atomic_numbers[j], 94);
                    const dx = @as(f64, coords[j * 3 + 0]) - xi;
                    const dy = @as(f64, coords[j * 3 + 1]) - yi;
                    const dz = @as(f64, coords[j * 3 + 2]) - zi_c;
                    const d_a = @sqrt(dx * dx + dy * dy + dz * dz);
                    if (d_a <= 1.0e-12) continue;
                    const d_b = d_a * bohr_inv;
                    const rcov_sum: f64 = rcov_i + self.d3_rcov[zj];
                    const arg = 16.0 * (rcov_sum / d_b - 1.0);
                    const s = 1.0 / (1.0 + @exp(-arg));
                    const dval_dda = s * (1.0 - s) * (-16.0 * rcov_sum / (d_b * d_b)) * bohr_inv;
                    const dE_dda = (g_cn[i] + g_cn[j]) * dval_dda;
                    const inv_d = 1.0 / d_a;
                    fout[i * 3 + 0] += @floatCast(dE_dda * dx * inv_d);
                    fout[i * 3 + 1] += @floatCast(dE_dda * dy * inv_d);
                    fout[i * 3 + 2] += @floatCast(dE_dda * dz * inv_d);
                    fout[j * 3 + 0] -= @floatCast(dE_dda * dx * inv_d);
                    fout[j * 3 + 1] -= @floatCast(dE_dda * dy * inv_d);
                    fout[j * 3 + 2] -= @floatCast(dE_dda * dz * inv_d);
                }
            }
        }
        return e_sum;
    }
};

fn convSvFwd(
    N: usize,
    E: usize,
    C: usize,
    G: usize,
    H: usize,
    d2features: bool,
    senders: []const u32,
    receivers: []const u32,
    feat: []const f32,
    gs: []const f32,
    gv: []const f32,
    agh: []const f32, // [C, G, H]
    avf_v_out: []f32, // [N, C, G, 3]
    pv_out: []f32, // [N, C, H, 3]
    out: []f32, // [N, C*G + C*H]
) void {
    const CG = C * G;
    const CH = C * H;
    const out_dim = CG + CH;
    @memset(avf_v_out, 0.0);
    @memset(out, 0.0);

    for (0..E) |e| {
        const i = senders[e];
        const j = receivers[e];
        for (0..C) |c| {
            for (0..G) |g| {
                const a_val = if (d2features) feat[(j * C + c) * G + g] else feat[j * C + c];
                const gsv = gs[e * G + g];
                out[i * out_dim + c * G + g] = @mulAdd(f32, a_val, gsv, out[i * out_dim + c * G + g]);
                const vo = ((i * C + c) * G + g) * 3;
                const go = (e * G + g) * 3;
                avf_v_out[vo + 0] = @mulAdd(f32, a_val, gv[go + 0], avf_v_out[vo + 0]);
                avf_v_out[vo + 1] = @mulAdd(f32, a_val, gv[go + 1], avf_v_out[vo + 1]);
                avf_v_out[vo + 2] = @mulAdd(f32, a_val, gv[go + 2], avf_v_out[vo + 2]);
            }
        }
    }

    for (0..N) |i| {
        for (0..C) |c| {
            for (0..H) |h| {
                var p0: f32 = 0.0;
                var p1: f32 = 0.0;
                var p2: f32 = 0.0;
                for (0..G) |g| {
                    const w = agh[(c * G + g) * H + h];
                    const vo = ((i * C + c) * G + g) * 3;
                    p0 = @mulAdd(f32, w, avf_v_out[vo + 0], p0);
                    p1 = @mulAdd(f32, w, avf_v_out[vo + 1], p1);
                    p2 = @mulAdd(f32, w, avf_v_out[vo + 2], p2);
                }
                const po = ((i * C + c) * H + h) * 3;
                pv_out[po + 0] = p0;
                pv_out[po + 1] = p1;
                pv_out[po + 2] = p2;
                out[i * out_dim + CG + c * H + h] = p0 * p0 + p1 * p1 + p2 * p2;
            }
        }
    }
}

fn convSvBwd(
    N: usize,
    E: usize,
    C: usize,
    G: usize,
    H: usize,
    d2features: bool,
    senders: []const u32,
    receivers: []const u32,
    feat: []const f32,
    gs: []const f32,
    gv: []const f32,
    agh: []const f32,
    pv: []const f32,
    g_out: []const f32, // [N, CG + CH]
    g_feat: []f32, // accumulated!
    g_gs: []f32, // accumulated!
    g_gv: []f32, // accumulated!
) void {
    const CG = C * G;
    const CH = C * H;
    const out_dim = CG + CH;

    // First compute g_avf_v_all [N, C, G, 3]
    const g_avf_v_all = std.heap.c_allocator.alloc(f32, N * C * G * 3) catch return;
    defer std.heap.c_allocator.free(g_avf_v_all);
    @memset(g_avf_v_all, 0.0);

    for (0..N) |i| {
        for (0..C) |c| {
            for (0..H) |h| {
                const gv_out = 2.0 * g_out[i * out_dim + CG + c * H + h];
                const po = ((i * C + c) * H + h) * 3;
                const gp0 = gv_out * pv[po + 0];
                const gp1 = gv_out * pv[po + 1];
                const gp2 = gv_out * pv[po + 2];
                for (0..G) |g| {
                    const w = agh[(c * G + g) * H + h];
                    const vo = ((i * C + c) * G + g) * 3;
                    g_avf_v_all[vo + 0] = @mulAdd(f32, w, gp0, g_avf_v_all[vo + 0]);
                    g_avf_v_all[vo + 1] = @mulAdd(f32, w, gp1, g_avf_v_all[vo + 1]);
                    g_avf_v_all[vo + 2] = @mulAdd(f32, w, gp2, g_avf_v_all[vo + 2]);
                }
            }
        }
    }

    for (0..E) |e| {
        const i = senders[e];
        const j = receivers[e];
        for (0..C) |c| {
            for (0..G) |g| {
                const a_idx = if (d2features) (j * C + c) * G + g else j * C + c;
                const a_val = feat[a_idx];
                const gs_idx = e * G + g;
                const g_s_ij = g_out[i * out_dim + c * G + g];
                const vo = ((i * C + c) * G + g) * 3;
                const go = gs_idx * 3;
                const gv0 = g_avf_v_all[vo + 0];
                const gv1 = g_avf_v_all[vo + 1];
                const gv2 = g_avf_v_all[vo + 2];
                g_feat[a_idx] += g_s_ij * gs[gs_idx] + gv0 * gv[go + 0] + gv1 * gv[go + 1] + gv2 * gv[go + 2];
                g_gs[gs_idx] += g_s_ij * a_val;
                g_gv[go + 0] += gv0 * a_val;
                g_gv[go + 1] += gv1 * a_val;
                g_gv[go + 2] += gv2 * a_val;
            }
        }
    }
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
