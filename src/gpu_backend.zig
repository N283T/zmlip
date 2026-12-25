//! Unified GPU backend dispatcher for `zmlip`, transparently supporting both
//! Apple Metal (macOS aarch64) and NVIDIA CUDA (Linux GNU via runtime `dlopen`).

const std = @import("std");
pub const metal = @import("metal_backend.zig");
pub const cuda = @import("cuda_backend.zig");

pub const enabled = metal.enabled or cuda.enabled;

pub const BackendChoice = enum {
    auto,
    gpu,
    cuda,
    metal,
    cpu,
};

pub const AutoreleasePool = struct {
    inner: metal.AutoreleasePool,

    pub fn push() AutoreleasePool {
        return .{ .inner = metal.AutoreleasePool.push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        self.inner.pop();
    }
};

pub const Buffer = union(enum) {
    metal: metal.Buffer,
    cuda: cuda.Buffer,

    pub fn byteLen(self: Buffer) usize {
        return switch (self) {
            .metal => |b| b.len,
            .cuda => |b| b.len,
        };
    }

    pub fn deinit(self: Buffer) void {
        switch (self) {
            .metal => |b| b.deinit(),
            .cuda => |b| b.deinit(),
        }
    }
};

pub const ScratchBuf = struct {
    buf: ?Buffer = null,

    pub fn ensure(self: *ScratchBuf, g: *const Engine, byte_len: usize) !Buffer {
        const need = @max(byte_len, 16);
        if (self.buf) |b| {
            if (b.byteLen() >= need) return b;
            b.deinit();
            self.buf = null;
        }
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
        try g.uploadF32(b, src);
        return b;
    }

    pub fn uploadU32(self: *ScratchBuf, g: *const Engine, src: []const u32) !Buffer {
        const b = try self.ensure(g, src.len * @sizeOf(u32));
        try g.uploadU32(b, src);
        return b;
    }

    pub fn deinit(self: *ScratchBuf) void {
        if (self.buf) |b| b.deinit();
        self.buf = null;
    }
};

pub const CommandBuffer = union(enum) {
    metal: metal.CommandBuffer,
    cuda: cuda.CommandBuffer,

    pub fn encoder(self: CommandBuffer) !Encoder {
        return switch (self) {
            .metal => |cb| .{ .metal = try cb.encoder() },
            .cuda => |cb| .{ .cuda = try cb.encoder() },
        };
    }

    pub fn commit(self: CommandBuffer) void {
        switch (self) {
            .metal => |cb| cb.commit(),
            .cuda => |cb| cb.commit(),
        }
    }

    pub fn wait(self: CommandBuffer) !void {
        switch (self) {
            .metal => |cb| try cb.wait(),
            .cuda => |cb| try cb.wait(),
        }
    }
};

pub const Encoder = union(enum) {
    metal: metal.Encoder,
    cuda: cuda.Encoder,

    pub fn end(self: Encoder) void {
        switch (self) {
            .metal => |e| e.end(),
            .cuda => |e| e.end(),
        }
    }
};

pub const Engine = union(enum) {
    metal: metal.Engine,
    cuda: cuda.Engine,

    pub fn openForBackend(backend: anytype) !?Engine {
        switch (backend) {
            .cpu => return null,
            .cuda => {
                if (cuda.Engine.open()) |e| return .{ .cuda = e };
                return error.CudaUnavailable;
            },
            .metal => {
                if (metal.Engine.open()) |e| return .{ .metal = e };
                return error.MetalUnavailable;
            },
            .gpu => {
                if (comptime cuda.enabled) {
                    if (cuda.Engine.open()) |e| return .{ .cuda = e };
                    return error.CudaUnavailable;
                }
                if (comptime metal.enabled) {
                    if (metal.Engine.open()) |e| return .{ .metal = e };
                    return error.MetalUnavailable;
                }
                return error.CudaUnavailable;
            },
            .auto => {
                if (comptime cuda.enabled) {
                    if (cuda.Engine.open()) |e| return .{ .cuda = e };
                }
                if (comptime metal.enabled) {
                    if (metal.Engine.open()) |e| return .{ .metal = e };
                }
                return null;
            },
        }
    }

    pub fn name(self: *const Engine) []const u8 {
        return switch (self.*) {
            .metal => |*e| e.name(),
            .cuda => |*e| e.name(),
        };
    }

    pub fn deinit(self: *Engine) void {
        switch (self.*) {
            .metal => |*e| e.deinit(),
            .cuda => |*e| e.deinit(),
        }
    }

    pub fn allocBuffer(self: *const Engine, byte_len: usize) !Buffer {
        return switch (self.*) {
            .metal => |*e| .{ .metal = try e.allocBuffer(byte_len) },
            .cuda => |*e| .{ .cuda = try e.allocBuffer(byte_len) },
        };
    }

    pub fn bufferFromRaw(self: *const Engine, bytes: []const u8) !Buffer {
        return switch (self.*) {
            .metal => |*e| .{ .metal = try e.bufferFromRaw(bytes) },
            .cuda => |*e| .{ .cuda = try e.bufferFromRaw(bytes) },
        };
    }

    pub fn bufferFromSlice(self: *const Engine, src: []const f32) !Buffer {
        return switch (self.*) {
            .metal => |*e| .{ .metal = try e.bufferFromSlice(src) },
            .cuda => |*e| .{ .cuda = try e.bufferFromSlice(src) },
        };
    }

    pub fn uploadF32(self: *const Engine, dst: Buffer, src: []const f32) !void {
        if (src.len == 0) return;
        const bytes = std.mem.sliceAsBytes(src);
        switch (self.*) {
            .metal => @memcpy(dst.metal.ptr[0..bytes.len], bytes),
            .cuda => |*e| try e.uploadBytes(dst.cuda, bytes),
        }
    }

    pub fn uploadU32(self: *const Engine, dst: Buffer, src: []const u32) !void {
        if (src.len == 0) return;
        const bytes = std.mem.sliceAsBytes(src);
        switch (self.*) {
            .metal => @memcpy(dst.metal.ptr[0..bytes.len], bytes),
            .cuda => |*e| try e.uploadBytes(dst.cuda, bytes),
        }
    }

    pub fn downloadF32(self: *const Engine, src: Buffer, dst: []f32) !void {
        if (dst.len == 0) return;
        switch (self.*) {
            .metal => @memcpy(dst, src.metal.slice(f32)[0..dst.len]),
            .cuda => |*e| try e.downloadBytes(src.cuda, std.mem.sliceAsBytes(dst)),
        }
    }

    pub fn zeroF32(self: *const Engine, dst: Buffer, count: usize) !void {
        if (count == 0) return;
        const nbytes = count * @sizeOf(f32);
        switch (self.*) {
            .metal => @memset(dst.metal.ptr[0..nbytes], 0),
            .cuda => |*e| try e.zeroBuffer(dst.cuda, nbytes),
        }
    }

    pub fn commandBuffer(self: *const Engine) !CommandBuffer {
        return switch (self.*) {
            .metal => |*e| .{ .metal = try e.commandBuffer() },
            .cuda => |*e| .{ .cuda = try e.commandBuffer() },
        };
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
        switch (self.*) {
            .metal => |*e| try e.runLinear(x.metal, w.metal, if (bias) |b| b.metal else null, y.metal, m, n, k, trans_w, apply_silu),
            .cuda => |*e| try e.runLinear(x.cuda, w.cuda, if (bias) |b| b.cuda else null, y.cuda, m, n, k, trans_w, apply_silu),
        }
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
        switch (self.*) {
            .metal => |*e| e.encodeGemm(enc.metal, x.metal, w.metal, if (bias) |b| b.metal else null, y.metal, m, n, k, trans_w, apply_silu),
            .cuda => |*e| e.encodeGemm(enc.cuda, x.cuda, w.cuda, if (bias) |b| b.cuda else null, y.cuda, m, n, k, trans_w, apply_silu),
        }
    }

    pub fn encodeRmsNormFwd(self: *const Engine, enc: Encoder, x: Buffer, w: Buffer, y: Buffer, inv_rms: Buffer, rows: usize, dim: usize, eps: f32) void {
        switch (self.*) {
            .metal => |*e| e.encodeRmsNormFwd(enc.metal, x.metal, w.metal, y.metal, inv_rms.metal, rows, dim, eps),
            .cuda => |*e| e.encodeRmsNormFwd(enc.cuda, x.cuda, w.cuda, y.cuda, inv_rms.cuda, rows, dim, eps),
        }
    }

    pub fn encodeRmsNormBwd(self: *const Engine, enc: Encoder, x: Buffer, w: Buffer, inv_rms: Buffer, dy: Buffer, dx: Buffer, rows: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeRmsNormBwd(enc.metal, x.metal, w.metal, inv_rms.metal, dy.metal, dx.metal, rows, dim),
            .cuda => |*e| e.encodeRmsNormBwd(enc.cuda, x.cuda, w.cuda, inv_rms.cuda, dy.cuda, dx.cuda, rows, dim),
        }
    }

    pub fn encodeSiluFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeSiluFwd(enc.metal, x.metal, y.metal, count),
            .cuda => |*e| e.encodeSiluFwd(enc.cuda, x.cuda, y.cuda, count),
        }
    }

    pub fn encodeSiluBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeSiluBwd(enc.metal, x.metal, dy.metal, dx.metal, count),
            .cuda => |*e| e.encodeSiluBwd(enc.cuda, x.cuda, dy.cuda, dx.cuda, count),
        }
    }

    pub fn encodeGeluFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeGeluFwd(enc.metal, x.metal, y.metal, count),
            .cuda => |*e| e.encodeGeluFwd(enc.cuda, x.cuda, y.cuda, count),
        }
    }

    pub fn encodeGeluBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeGeluBwd(enc.metal, x.metal, dy.metal, dx.metal, count),
            .cuda => |*e| e.encodeGeluBwd(enc.cuda, x.cuda, dy.cuda, dx.cuda, count),
        }
    }

    pub fn encodeAddVec(self: *const Engine, enc: Encoder, a: Buffer, b: Buffer, out: Buffer, count: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeAddVec(enc.metal, a.metal, b.metal, out.metal, count),
            .cuda => |*e| e.encodeAddVec(enc.cuda, a.cuda, b.cuda, out.cuda, count),
        }
    }

    pub fn encodeAddBiasRow(self: *const Engine, enc: Encoder, x: Buffer, bias: Buffer, out: Buffer, rows: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeAddBiasRow(enc.metal, x.metal, bias.metal, out.metal, rows, dim),
            .cuda => |*e| e.encodeAddBiasRow(enc.cuda, x.cuda, bias.cuda, out.cuda, rows, dim),
        }
    }

    pub fn encodeAttnGates(self: *const Engine, enc: Encoder, e_feat: Buffer, wr: Buffer, br: Buffer, ws: Buffer, bs: Buffer, env: Buffer, r_sig: Buffer, s_sig: Buffer, r_attn: Buffer, s_attn: Buffer, n_edges: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeAttnGates(enc.metal, e_feat.metal, wr.metal, br.metal, ws.metal, bs.metal, env.metal, r_sig.metal, s_sig.metal, r_attn.metal, s_attn.metal, n_edges, dim),
            .cuda => |*e| e.encodeAttnGates(enc.cuda, e_feat.cuda, wr.cuda, br.cuda, ws.cuda, bs.cuda, env.cuda, r_sig.cuda, s_sig.cuda, r_attn.cuda, s_attn.cuda, n_edges, dim),
        }
    }

    pub fn encodeEdgeConcat3(self: *const Engine, enc: Encoder, e_feat: Buffer, h: Buffer, senders: Buffer, receivers: Buffer, out: Buffer, n_edges: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeEdgeConcat3(enc.metal, e_feat.metal, h.metal, senders.metal, receivers.metal, out.metal, n_edges, dim),
            .cuda => |*e| e.encodeEdgeConcat3(enc.cuda, e_feat.cuda, h.cuda, senders.cuda, receivers.cuda, out.cuda, n_edges, dim),
        }
    }

    pub fn encodeCsrScatterAgg(self: *const Engine, enc: Encoder, e_upd: Buffer, r_attn: Buffer, s_attn: Buffer, recv_ptr: Buffer, recv_idx: Buffer, send_ptr: Buffer, send_idx: Buffer, recv_agg: Buffer, send_agg: Buffer, n_nodes: usize, n_edges: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeCsrScatterAgg(enc.metal, e_upd.metal, r_attn.metal, s_attn.metal, recv_ptr.metal, recv_idx.metal, send_ptr.metal, send_idx.metal, recv_agg.metal, send_agg.metal, n_nodes, n_edges, dim),
            .cuda => |*e| e.encodeCsrScatterAgg(enc.cuda, e_upd.cuda, r_attn.cuda, s_attn.cuda, recv_ptr.cuda, recv_idx.cuda, send_ptr.cuda, send_idx.cuda, recv_agg.cuda, send_agg.cuda, n_nodes, n_edges, dim),
        }
    }

    pub fn encodeNodeConcat3(self: *const Engine, enc: Encoder, h: Buffer, recv_agg: Buffer, send_agg: Buffer, out: Buffer, n_nodes: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeNodeConcat3(enc.metal, h.metal, recv_agg.metal, send_agg.metal, out.metal, n_nodes, dim),
            .cuda => |*e| e.encodeNodeConcat3(enc.cuda, h.cuda, recv_agg.cuda, send_agg.cuda, out.cuda, n_nodes, dim),
        }
    }

    pub fn encodeMeanPool(self: *const Engine, enc: Encoder, h: Buffer, out: Buffer, n_nodes: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeMeanPool(enc.metal, h.metal, out.metal, n_nodes, dim),
            .cuda => |*e| e.encodeMeanPool(enc.cuda, h.cuda, out.cuda, n_nodes, dim),
        }
    }

    pub fn encodeBwdEupd(self: *const Engine, enc: Encoder, d_node_cat: Buffer, de: Buffer, e_upd: Buffer, r_attn: Buffer, s_attn: Buffer, senders: Buffer, receivers: Buffer, d_e_upd: Buffer, d_r_attn: Buffer, d_s_attn: Buffer, n_edges: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeBwdEupd(enc.metal, d_node_cat.metal, de.metal, e_upd.metal, r_attn.metal, s_attn.metal, senders.metal, receivers.metal, d_e_upd.metal, d_r_attn.metal, d_s_attn.metal, n_edges, dim),
            .cuda => |*e| e.encodeBwdEupd(enc.cuda, d_node_cat.cuda, de.cuda, e_upd.cuda, r_attn.cuda, s_attn.cuda, senders.cuda, receivers.cuda, d_e_upd.cuda, d_r_attn.cuda, d_s_attn.cuda, n_edges, dim),
        }
    }

    pub fn encodeBwdNodeAccum(self: *const Engine, enc: Encoder, dh: Buffer, d_node_cat: Buffer, d_edge_cat: Buffer, recv_ptr: Buffer, recv_idx: Buffer, send_ptr: Buffer, send_idx: Buffer, dh_prev: Buffer, n_nodes: usize, n_edges: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeBwdNodeAccum(enc.metal, dh.metal, d_node_cat.metal, d_edge_cat.metal, recv_ptr.metal, recv_idx.metal, send_ptr.metal, send_idx.metal, dh_prev.metal, n_nodes, n_edges, dim),
            .cuda => |*e| e.encodeBwdNodeAccum(enc.cuda, dh.cuda, d_node_cat.cuda, d_edge_cat.cuda, recv_ptr.cuda, recv_idx.cuda, send_ptr.cuda, send_idx.cuda, dh_prev.cuda, n_nodes, n_edges, dim),
        }
    }

    pub fn encodeBwdEdgeAccum(self: *const Engine, enc: Encoder, de: Buffer, d_edge_cat: Buffer, r_sig: Buffer, s_sig: Buffer, d_r_attn: Buffer, d_s_attn: Buffer, env: Buffer, wr: Buffer, ws: Buffer, de_prev: Buffer, d_env: Buffer, n_edges: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeBwdEdgeAccum(enc.metal, de.metal, d_edge_cat.metal, r_sig.metal, s_sig.metal, d_r_attn.metal, d_s_attn.metal, env.metal, wr.metal, ws.metal, de_prev.metal, d_env.metal, n_edges, dim),
            .cuda => |*e| e.encodeBwdEdgeAccum(enc.cuda, de.cuda, d_edge_cat.cuda, r_sig.cuda, s_sig.cuda, d_r_attn.cuda, d_s_attn.cuda, env.cuda, wr.cuda, ws.cuda, de_prev.cuda, d_env.cuda, n_edges, dim),
        }
    }

    pub fn encodeSiluScaledFwd(self: *const Engine, enc: Encoder, x: Buffer, y: Buffer, count: usize, scale: f32) void {
        switch (self.*) {
            .metal => |*e| e.encodeSiluScaledFwd(enc.metal, x.metal, y.metal, count, scale),
            .cuda => |*e| e.encodeSiluScaledFwd(enc.cuda, x.cuda, y.cuda, count, scale),
        }
    }

    pub fn encodeSiluScaledBwd(self: *const Engine, enc: Encoder, x: Buffer, dy: Buffer, dx: Buffer, count: usize, scale: f32) void {
        switch (self.*) {
            .metal => |*e| e.encodeSiluScaledBwd(enc.metal, x.metal, dy.metal, dx.metal, count, scale),
            .cuda => |*e| e.encodeSiluScaledBwd(enc.cuda, x.cuda, dy.cuda, dx.cuda, count, scale),
        }
    }

    pub fn encodeMaceMsgFwd(self: *const Engine, enc: Encoder, h_up: Buffer, tp_w: Buffer, sh: Buffer, senders: Buffer, recv_ptr: Buffer, recv_idx: Buffer, msg: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceMsgFwd(enc.metal, h_up.metal, tp_w.metal, sh.metal, senders.metal, recv_ptr.metal, recv_idx.metal, msg.metal, n_nodes, n_edges, channels),
            .cuda => |*e| e.encodeMaceMsgFwd(enc.cuda, h_up.cuda, tp_w.cuda, sh.cuda, senders.cuda, recv_ptr.cuda, recv_idx.cuda, msg.cuda, n_nodes, n_edges, channels),
        }
    }

    pub fn encodeMaceLinSkipFwd(self: *const Engine, enc: Encoder, msg: Buffer, lin: Buffer, skip: Buffer, type_idx: Buffer, a_out: Buffer, n_nodes: usize, n_elem: usize, channels: usize, has_skip: bool, inv_avg: f32) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceLinSkipFwd(enc.metal, msg.metal, lin.metal, skip.metal, type_idx.metal, a_out.metal, n_nodes, n_elem, channels, has_skip, inv_avg),
            .cuda => |*e| e.encodeMaceLinSkipFwd(enc.cuda, msg.cuda, lin.cuda, skip.cuda, type_idx.cuda, a_out.cuda, n_nodes, n_elem, channels, has_skip, inv_avg),
        }
    }

    pub fn encodeMaceSymFwd(self: *const Engine, enc: Encoder, a_basis: Buffer, type_idx: Buffer, w1: Buffer, w2: Buffer, w3: Buffer, u1i: Buffer, u1v: Buffer, u2i: Buffer, u2v: Buffer, u3i: Buffer, u3v: Buffer, out: Buffer, n_nodes: usize, channels: usize, n_u1: usize, n_u2: usize, n_u3: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceSymFwd(enc.metal, a_basis.metal, type_idx.metal, w1.metal, w2.metal, w3.metal, u1i.metal, u1v.metal, u2i.metal, u2v.metal, u3i.metal, u3v.metal, out.metal, n_nodes, channels, n_u1, n_u2, n_u3),
            .cuda => |*e| e.encodeMaceSymFwd(enc.cuda, a_basis.cuda, type_idx.cuda, w1.cuda, w2.cuda, w3.cuda, u1i.cuda, u1v.cuda, u2i.cuda, u2v.cuda, u3i.cuda, u3v.cuda, out.cuda, n_nodes, channels, n_u1, n_u2, n_u3),
        }
    }

    pub fn encodeMaceSymBwd(self: *const Engine, enc: Encoder, a_basis: Buffer, g_prod: Buffer, type_idx: Buffer, w1: Buffer, w2: Buffer, w3: Buffer, u1i: Buffer, u1v: Buffer, u2i: Buffer, u2v: Buffer, u3i: Buffer, u3v: Buffer, g_abasis: Buffer, n_nodes: usize, channels: usize, n_u1: usize, n_u2: usize, n_u3: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceSymBwd(enc.metal, a_basis.metal, g_prod.metal, type_idx.metal, w1.metal, w2.metal, w3.metal, u1i.metal, u1v.metal, u2i.metal, u2v.metal, u3i.metal, u3v.metal, g_abasis.metal, n_nodes, channels, n_u1, n_u2, n_u3),
            .cuda => |*e| e.encodeMaceSymBwd(enc.cuda, a_basis.cuda, g_prod.cuda, type_idx.cuda, w1.cuda, w2.cuda, w3.cuda, u1i.cuda, u1v.cuda, u2i.cuda, u2v.cuda, u3i.cuda, u3v.cuda, g_abasis.cuda, n_nodes, channels, n_u1, n_u2, n_u3),
        }
    }

    pub fn encodeMaceLinSkipBwd(self: *const Engine, enc: Encoder, g_a: Buffer, lin: Buffer, skip: Buffer, type_idx: Buffer, g_msg: Buffer, n_nodes: usize, n_elem: usize, channels: usize, has_skip: bool, inv_avg: f32) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceLinSkipBwd(enc.metal, g_a.metal, lin.metal, skip.metal, type_idx.metal, g_msg.metal, n_nodes, n_elem, channels, has_skip, inv_avg),
            .cuda => |*e| e.encodeMaceLinSkipBwd(enc.cuda, g_a.cuda, lin.cuda, skip.cuda, type_idx.cuda, g_msg.cuda, n_nodes, n_elem, channels, has_skip, inv_avg),
        }
    }

    pub fn encodeMaceMsgBwdEdge(self: *const Engine, enc: Encoder, g_msg: Buffer, h_up: Buffer, tp_w: Buffer, sh: Buffer, senders: Buffer, receivers: Buffer, g_tp_w: Buffer, g_sh: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceMsgBwdEdge(enc.metal, g_msg.metal, h_up.metal, tp_w.metal, sh.metal, senders.metal, receivers.metal, g_tp_w.metal, g_sh.metal, n_nodes, n_edges, channels),
            .cuda => |*e| e.encodeMaceMsgBwdEdge(enc.cuda, g_msg.cuda, h_up.cuda, tp_w.cuda, sh.cuda, senders.cuda, receivers.cuda, g_tp_w.cuda, g_sh.cuda, n_nodes, n_edges, channels),
        }
    }

    pub fn encodeMaceMsgBwdNode(self: *const Engine, enc: Encoder, g_msg: Buffer, tp_w: Buffer, sh: Buffer, receivers: Buffer, send_ptr: Buffer, send_idx: Buffer, g_h_up: Buffer, n_nodes: usize, n_edges: usize, channels: usize) void {
        switch (self.*) {
            .metal => |*e| e.encodeMaceMsgBwdNode(enc.metal, g_msg.metal, tp_w.metal, sh.metal, receivers.metal, send_ptr.metal, send_idx.metal, g_h_up.metal, n_nodes, n_edges, channels),
            .cuda => |*e| e.encodeMaceMsgBwdNode(enc.cuda, g_msg.cuda, tp_w.cuda, sh.cuda, receivers.cuda, send_ptr.cuda, send_idx.cuda, g_h_up.cuda, n_nodes, n_edges, channels),
        }
    }
};

test "gpu_backend device selection" {
    const cpu_res = try Engine.openForBackend(BackendChoice.cpu);
    try std.testing.expect(cpu_res == null);

    if (comptime !cuda.enabled) {
        try std.testing.expectError(error.CudaUnavailable, Engine.openForBackend(BackendChoice.cuda));
    }
    if (comptime !metal.enabled) {
        try std.testing.expectError(error.MetalUnavailable, Engine.openForBackend(BackendChoice.metal));
    }
}
