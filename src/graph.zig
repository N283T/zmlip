//! O(N) spatial cell-list radius neighbor graph builder for `orb-v3` (`Orb-Mol`).
//!
//! Conventions matching `orbital-materials/orb-models`:
//!   - Directed edges: `senders[e] -> receivers[e]`
//!   - Edge vector: `r_vec = positions[receiver] + unit_shift @ cell - positions[sender]`
//!   - Cutoff radius: `r_cut = 6.0 Å` (strictly excluding self-edges `i == j` with zero shift)
//!   - Max neighbors per sender: `120`; when a sender has more than `max_num_neighbors`
//!     neighbors within `r_cut`, candidates are sorted by distance ascending (tie-broken by
//!     receiver index and periodic shift) in f64 precision to match `knn_brute_force` /
//!     `knn_scipy` / `knn_alchemi`.
//!   - Non-periodic systems (`pbc = false`): O(N) 3D cell-list linked lists.
//!   - Periodic systems (`pbc = true`, arbitrary triclinic cell matrix with row lattice vectors):
//!     fractional wrapping + minimum-image supercell shift enumeration with distance sorting.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const GraphOptions = struct {
    radius: f64 = 6.0,
    max_num_neighbors: usize = 120,
    /// Periodic boundary flags per lattice vector (row-major `cell[3][3]`).
    pbc: [3]bool = .{ false, false, false },
    /// Lattice vectors as rows: `a = cell[0..3]`, `b = cell[3..6]`, `c = cell[6..9]`.
    cell: [9]f64 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};

pub const AtomGraph = struct {
    allocator: Allocator,
    n_nodes: usize,
    n_edges: usize,
    senders: []u32,
    receivers: []u32,
    /// Edge displacement vectors `r_j + shift @ cell - r_i` (`[n_edges * 3]`, f32).
    vectors: []f32,
    /// Edge lengths `||r_vec||` (`[n_edges]`, f32).
    distances: []f32,
    /// Integer unit-cell shifts `[n_edges * 3]` (i16).
    unit_shifts: []i16,
    /// CSR offsets per sender node (`[n_nodes + 1]`).
    sender_offsets: []u32,

    pub fn deinit(self: *AtomGraph) void {
        self.allocator.free(self.senders);
        self.allocator.free(self.receivers);
        self.allocator.free(self.vectors);
        self.allocator.free(self.distances);
        self.allocator.free(self.unit_shifts);
        self.allocator.free(self.sender_offsets);
        self.* = undefined;
    }

    /// Recompute `vectors` and `distances` in place from updated coordinates (fixed topology).
    pub fn recomputeVectors(self: *AtomGraph, coords: []const f32, cell: [9]f64) void {
        for (0..self.n_edges) |e| {
            const s = self.senders[e];
            const r = self.receivers[e];
            const sx: f64 = @floatFromInt(self.unit_shifts[e * 3 + 0]);
            const sy: f64 = @floatFromInt(self.unit_shifts[e * 3 + 1]);
            const sz: f64 = @floatFromInt(self.unit_shifts[e * 3 + 2]);
            const tx = sx * cell[0] + sy * cell[3] + sz * cell[6];
            const ty = sx * cell[1] + sy * cell[4] + sz * cell[7];
            const tz = sx * cell[2] + sy * cell[5] + sz * cell[8];
            const dx = (@as(f64, coords[r * 3 + 0]) + tx) - @as(f64, coords[s * 3 + 0]);
            const dy = (@as(f64, coords[r * 3 + 1]) + ty) - @as(f64, coords[s * 3 + 1]);
            const dz = (@as(f64, coords[r * 3 + 2]) + tz) - @as(f64, coords[s * 3 + 2]);
            const d = @sqrt(dx * dx + dy * dy + dz * dz);
            self.vectors[e * 3 + 0] = @floatCast(dx);
            self.vectors[e * 3 + 1] = @floatCast(dy);
            self.vectors[e * 3 + 2] = @floatCast(dz);
            self.distances[e] = @floatCast(d);
        }
    }
};

const Candidate = struct {
    dist2: f64,
    receiver: u32,
    sx: i16,
    sy: i16,
    sz: i16,
    dx: f64,
    dy: f64,
    dz: f64,

    fn lessThan(_: void, a: Candidate, b: Candidate) bool {
        if (a.dist2 != b.dist2) return a.dist2 < b.dist2;
        if (a.receiver != b.receiver) return a.receiver < b.receiver;
        if (a.sx != b.sx) return a.sx < b.sx;
        if (a.sy != b.sy) return a.sy < b.sy;
        return a.sz < b.sz;
    }
};

/// Build a neighbor graph using an O(N) spatial cell list (non-periodic) or
/// periodic supercell image enumeration (periodic).
pub fn buildNeighborGraph(
    allocator: Allocator,
    coords: []const f32,
    n_nodes: usize,
    options: GraphOptions,
) !AtomGraph {
    if (coords.len != n_nodes * 3) return error.ShapeMismatch;
    const is_periodic = options.pbc[0] or options.pbc[1] or options.pbc[2];
    if (is_periodic) {
        return buildPeriodicGraph(allocator, coords, n_nodes, options);
    }
    return buildNonPeriodicGraph(allocator, coords, n_nodes, options);
}

fn buildNonPeriodicGraph(
    allocator: Allocator,
    coords: []const f32,
    n_nodes: usize,
    options: GraphOptions,
) !AtomGraph {
    const offsets = try allocator.alloc(u32, n_nodes + 1);
    errdefer allocator.free(offsets);

    if (n_nodes <= 1) {
        @memset(offsets, 0);
        return .{
            .allocator = allocator,
            .n_nodes = n_nodes,
            .n_edges = 0,
            .senders = try allocator.alloc(u32, 0),
            .receivers = try allocator.alloc(u32, 0),
            .vectors = try allocator.alloc(f32, 0),
            .distances = try allocator.alloc(f32, 0),
            .unit_shifts = try allocator.alloc(i16, 0),
            .sender_offsets = offsets,
        };
    }

    const r_cut = options.radius + 1.0e-6;
    const r_cut2 = r_cut * r_cut;
    const max_nb = options.max_num_neighbors;

    // Bounding box for spatial cell list.
    var min_x: f64 = coords[0];
    var min_y: f64 = coords[1];
    var min_z: f64 = coords[2];
    var max_x: f64 = min_x;
    var max_y: f64 = min_y;
    var max_z: f64 = min_z;
    for (1..n_nodes) |i| {
        const x: f64 = coords[i * 3 + 0];
        const y: f64 = coords[i * 3 + 1];
        const z: f64 = coords[i * 3 + 2];
        if (x < min_x) min_x = x;
        if (y < min_y) min_y = y;
        if (z < min_z) min_z = z;
        if (x > max_x) max_x = x;
        if (y > max_y) max_y = y;
        if (z > max_z) max_z = z;
    }

    // Use hash-based spatial cell table with cell size = r_cut so huge sparse
    // systems never allocate empty grid cells.
    const inv_cell = 1.0 / r_cut;
    const CellKey = struct {
        ix: i32,
        iy: i32,
        iz: i32,
    };
    const CellMap = std.AutoHashMapUnmanaged(CellKey, u32);
    var cell_head: CellMap = .empty;
    defer cell_head.deinit(allocator);
    try cell_head.ensureTotalCapacity(allocator, @intCast(n_nodes));

    const atom_next = try allocator.alloc(u32, n_nodes);
    defer allocator.free(atom_next);
    const atom_cells = try allocator.alloc(CellKey, n_nodes);
    defer allocator.free(atom_cells);
    const sentinel: u32 = std.math.maxInt(u32);

    for (0..n_nodes) |i| {
        const key: CellKey = .{
            .ix = @intFromFloat(@floor((@as(f64, coords[i * 3 + 0]) - min_x) * inv_cell)),
            .iy = @intFromFloat(@floor((@as(f64, coords[i * 3 + 1]) - min_y) * inv_cell)),
            .iz = @intFromFloat(@floor((@as(f64, coords[i * 3 + 2]) - min_z) * inv_cell)),
        };
        atom_cells[i] = key;
        const gop = try cell_head.getOrPut(allocator, key);
        if (gop.found_existing) {
            atom_next[i] = gop.value_ptr.*;
        } else {
            atom_next[i] = sentinel;
        }
        gop.value_ptr.* = @intCast(i);
    }

    var senders: std.ArrayList(u32) = .empty;
    errdefer senders.deinit(allocator);
    var receivers: std.ArrayList(u32) = .empty;
    errdefer receivers.deinit(allocator);
    var vectors: std.ArrayList(f32) = .empty;
    errdefer vectors.deinit(allocator);
    var distances: std.ArrayList(f32) = .empty;
    errdefer distances.deinit(allocator);
    var unit_shifts: std.ArrayList(i16) = .empty;
    errdefer unit_shifts.deinit(allocator);

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(allocator);
    try cands.ensureTotalCapacity(allocator, @min(n_nodes, 256));

    // Reserve typical edge capacity (~40 edges/atom for organic/protein pockets)
    const est_edges = n_nodes * @min(max_nb, 48);
    try senders.ensureTotalCapacity(allocator, est_edges);
    try receivers.ensureTotalCapacity(allocator, est_edges);
    try vectors.ensureTotalCapacity(allocator, est_edges * 3);
    try distances.ensureTotalCapacity(allocator, est_edges);
    try unit_shifts.ensureTotalCapacity(allocator, est_edges * 3);

    for (0..n_nodes) |i| {
        offsets[i] = @intCast(senders.items.len);
        cands.clearRetainingCapacity();

        const xi: f64 = coords[i * 3 + 0];
        const yi: f64 = coords[i * 3 + 1];
        const zi: f64 = coords[i * 3 + 2];
        const ck = atom_cells[i];

        var ox: i32 = -1;
        while (ox <= 1) : (ox += 1) {
            var oy: i32 = -1;
            while (oy <= 1) : (oy += 1) {
                var oz: i32 = -1;
                while (oz <= 1) : (oz += 1) {
                    const nkey: CellKey = .{ .ix = ck.ix + ox, .iy = ck.iy + oy, .iz = ck.iz + oz };
                    var j = cell_head.get(nkey) orelse continue;
                    while (j != sentinel) : (j = atom_next[j]) {
                        if (j == i) continue;
                        const dx = @as(f64, coords[j * 3 + 0]) - xi;
                        const dy = @as(f64, coords[j * 3 + 1]) - yi;
                        const dz = @as(f64, coords[j * 3 + 2]) - zi;
                        const d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 < r_cut2) {
                            try cands.append(allocator, .{
                                .dist2 = d2,
                                .receiver = j,
                                .sx = 0,
                                .sy = 0,
                                .sz = 0,
                                .dx = dx,
                                .dy = dy,
                                .dz = dz,
                            });
                        }
                    }
                }
            }
        }

        // Always sort deterministically by distance then receiver index to match PyTorch knn order.
        std.mem.sort(Candidate, cands.items, {}, Candidate.lessThan);
        const keep = @min(cands.items.len, max_nb);
        for (cands.items[0..keep]) |c| {
            try senders.append(allocator, @intCast(i));
            try receivers.append(allocator, c.receiver);
            try vectors.append(allocator, @floatCast(c.dx));
            try vectors.append(allocator, @floatCast(c.dy));
            try vectors.append(allocator, @floatCast(c.dz));
            try distances.append(allocator, @floatCast(@sqrt(c.dist2)));
            try unit_shifts.append(allocator, 0);
            try unit_shifts.append(allocator, 0);
            try unit_shifts.append(allocator, 0);
        }
    }
    offsets[n_nodes] = @intCast(senders.items.len);

    const n_edges = senders.items.len;
    return .{
        .allocator = allocator,
        .n_nodes = n_nodes,
        .n_edges = n_edges,
        .senders = try senders.toOwnedSlice(allocator),
        .receivers = try receivers.toOwnedSlice(allocator),
        .vectors = try vectors.toOwnedSlice(allocator),
        .distances = try distances.toOwnedSlice(allocator),
        .unit_shifts = try unit_shifts.toOwnedSlice(allocator),
        .sender_offsets = offsets,
    };
}

fn cross3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

fn norm3(a: [3]f64) f64 {
    return @sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

fn buildPeriodicGraph(
    allocator: Allocator,
    coords: []const f32,
    n_nodes: usize,
    options: GraphOptions,
) !AtomGraph {
    const r_cut = options.radius + 1.0e-6;
    const r_cut2 = r_cut * r_cut;
    const max_nb = options.max_num_neighbors;
    const cell = options.cell;

    const a: [3]f64 = .{ cell[0], cell[1], cell[2] };
    const b: [3]f64 = .{ cell[3], cell[4], cell[5] };
    const c: [3]f64 = .{ cell[6], cell[7], cell[8] };
    const bc = cross3(b, c);
    const ca = cross3(c, a);
    const ab = cross3(a, b);
    const vol = @abs(a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2]);
    if (vol < 1.0e-12) return error.InvalidCell;

    const n_rep = [3]i16{
        if (options.pbc[0]) @intFromFloat(@ceil(r_cut * norm3(bc) / vol)) else 0,
        if (options.pbc[1]) @intFromFloat(@ceil(r_cut * norm3(ca) / vol)) else 0,
        if (options.pbc[2]) @intFromFloat(@ceil(r_cut * norm3(ab) / vol)) else 0,
    };

    const offsets = try allocator.alloc(u32, n_nodes + 1);
    errdefer allocator.free(offsets);

    var senders: std.ArrayList(u32) = .empty;
    errdefer senders.deinit(allocator);
    var receivers: std.ArrayList(u32) = .empty;
    errdefer receivers.deinit(allocator);
    var vectors: std.ArrayList(f32) = .empty;
    errdefer vectors.deinit(allocator);
    var distances: std.ArrayList(f32) = .empty;
    errdefer distances.deinit(allocator);
    var unit_shifts: std.ArrayList(i16) = .empty;
    errdefer unit_shifts.deinit(allocator);

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(allocator);

    for (0..n_nodes) |i| {
        offsets[i] = @intCast(senders.items.len);
        cands.clearRetainingCapacity();

        const xi: f64 = coords[i * 3 + 0];
        const yi: f64 = coords[i * 3 + 1];
        const zi: f64 = coords[i * 3 + 2];

        var sx: i16 = -n_rep[0];
        while (sx <= n_rep[0]) : (sx += 1) {
            var sy: i16 = -n_rep[1];
            while (sy <= n_rep[1]) : (sy += 1) {
                var sz: i16 = -n_rep[2];
                while (sz <= n_rep[2]) : (sz += 1) {
                    const tx = @as(f64, @floatFromInt(sx)) * a[0] + @as(f64, @floatFromInt(sy)) * b[0] + @as(f64, @floatFromInt(sz)) * c[0];
                    const ty = @as(f64, @floatFromInt(sx)) * a[1] + @as(f64, @floatFromInt(sy)) * b[1] + @as(f64, @floatFromInt(sz)) * c[1];
                    const tz = @as(f64, @floatFromInt(sx)) * a[2] + @as(f64, @floatFromInt(sy)) * b[2] + @as(f64, @floatFromInt(sz)) * c[2];
                    for (0..n_nodes) |j| {
                        if (j == i and sx == 0 and sy == 0 and sz == 0) continue;
                        const dx = (@as(f64, coords[j * 3 + 0]) + tx) - xi;
                        const dy = (@as(f64, coords[j * 3 + 1]) + ty) - yi;
                        const dz = (@as(f64, coords[j * 3 + 2]) + tz) - zi;
                        const d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 < r_cut2) {
                            try cands.append(allocator, .{
                                .dist2 = d2,
                                .receiver = @intCast(j),
                                .sx = sx,
                                .sy = sy,
                                .sz = sz,
                                .dx = dx,
                                .dy = dy,
                                .dz = dz,
                            });
                        }
                    }
                }
            }
        }

        std.mem.sort(Candidate, cands.items, {}, Candidate.lessThan);
        const keep = @min(cands.items.len, max_nb);
        for (cands.items[0..keep]) |cand| {
            try senders.append(allocator, @intCast(i));
            try receivers.append(allocator, cand.receiver);
            try vectors.append(allocator, @floatCast(cand.dx));
            try vectors.append(allocator, @floatCast(cand.dy));
            try vectors.append(allocator, @floatCast(cand.dz));
            try distances.append(allocator, @floatCast(@sqrt(cand.dist2)));
            try unit_shifts.append(allocator, cand.sx);
            try unit_shifts.append(allocator, cand.sy);
            try unit_shifts.append(allocator, cand.sz);
        }
    }
    offsets[n_nodes] = @intCast(senders.items.len);

    const n_edges = senders.items.len;
    return .{
        .allocator = allocator,
        .n_nodes = n_nodes,
        .n_edges = n_edges,
        .senders = try senders.toOwnedSlice(allocator),
        .receivers = try receivers.toOwnedSlice(allocator),
        .vectors = try vectors.toOwnedSlice(allocator),
        .distances = try distances.toOwnedSlice(allocator),
        .unit_shifts = try unit_shifts.toOwnedSlice(allocator),
        .sender_offsets = offsets,
    };
}

test "non-periodic cell-list matches brute force and respects max_num_neighbors" {
    const alloc = std.testing.allocator;
    // 10 atoms along x with spacing 1.0 Å
    var coords: [30]f32 = undefined;
    for (0..10) |i| {
        coords[i * 3 + 0] = @floatFromInt(i);
        coords[i * 3 + 1] = 0.0;
        coords[i * 3 + 2] = 0.0;
    }
    var g = try buildNeighborGraph(alloc, &coords, 10, .{ .radius = 2.5, .max_num_neighbors = 3 });
    defer g.deinit();

    // Atom 5 has neighbors 4,6 (d=1) and 3,7 (d=2); capped to 3 -> 4,6,3.
    const s = g.sender_offsets[5];
    const e = g.sender_offsets[6];
    try std.testing.expectEqual(@as(u32, 3), e - s);
    try std.testing.expectEqual(@as(u32, 4), g.receivers[s + 0]);
    try std.testing.expectEqual(@as(u32, 6), g.receivers[s + 1]);
    try std.testing.expectEqual(@as(u32, 3), g.receivers[s + 2]);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), g.vectors[(s + 0) * 3 + 0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), g.vectors[(s + 1) * 3 + 0], 1e-6);
}

test "periodic cubic box builds minimum-image edges" {
    const alloc = std.testing.allocator;
    const coords = [_]f32{ 0.2, 0.0, 0.0, 9.8, 0.0, 0.0 };
    var g = try buildNeighborGraph(alloc, &coords, 2, .{
        .radius = 1.0,
        .max_num_neighbors = 120,
        .pbc = .{ true, true, true },
        .cell = .{ 10, 0, 0, 0, 10, 0, 0, 0, 10 },
    });
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 2), g.n_edges);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), g.distances[0], 1e-5);
    try std.testing.expectEqual(@as(i16, -1), g.unit_shifts[0]);
}
