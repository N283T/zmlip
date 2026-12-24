//! Pure-Zig L-BFGS geometry optimizer (ASE-style step scaling + max displacement cap)
//! with optional fixed-atom mask for constrained pocket/backbone relaxation.

const std = @import("std");
const Allocator = std.mem.Allocator;
const orb = @import("orb.zig");

pub const RelaxOptions = struct {
    fmax: f32 = 0.05,
    max_steps: usize = 200,
    memory: usize = 10,
    max_step: f32 = 0.2,
    alpha: f32 = 70.0,
    total_charge: f32 = 0.0,
    spin_multiplicity: f32 = 1.0,
    /// Optional mask of length `n_atoms`: true means atom is held fixed (force zeroed).
    fixed_mask: ?[]const bool = null,
    pbc: [3]bool = .{ false, false, false },
    cell: [9]f64 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    verbose: bool = false,
};

pub const RelaxResult = struct {
    allocator: Allocator,
    coords: []f32,
    initial_energy_ev: f64,
    final_energy_ev: f64,
    initial_fmax: f32,
    final_fmax: f32,
    steps: usize,
    converged: bool,

    pub fn deinit(self: *RelaxResult) void {
        self.allocator.free(self.coords);
        self.* = undefined;
    }
};

fn computeFmax(forces: []const f32, fixed_mask: ?[]const bool) f32 {
    const n = forces.len / 3;
    var mx: f32 = 0.0;
    for (0..n) |i| {
        if (fixed_mask) |fm| {
            if (fm[i]) continue;
        }
        const fx = forces[i * 3 + 0];
        const fy = forces[i * 3 + 1];
        const fz = forces[i * 3 + 2];
        const mag = @sqrt(fx * fx + fy * fy + fz * fz);
        if (mag > mx) mx = mag;
    }
    return mx;
}

fn dot(a: []const f32, b: []const f32) f64 {
    var s: f64 = 0.0;
    for (0..a.len) |i| s += @as(f64, a[i]) * @as(f64, b[i]);
    return s;
}

/// Optimize atomic coordinates in place on a copy using limited-memory BFGS.
pub fn relax(
    allocator: Allocator,
    model: *const orb.OrbModel,
    atomic_numbers: []const u8,
    init_coords: []const f32,
    opts: RelaxOptions,
) !RelaxResult {
    const n = atomic_numbers.len;
    const dim = n * 3;
    if (init_coords.len != dim) return error.ShapeMismatch;
    if (opts.fixed_mask) |fm| {
        if (fm.len != n) return error.ShapeMismatch;
    }

    const pos = try allocator.alloc(f32, dim);
    errdefer allocator.free(pos);
    @memcpy(pos, init_coords);

    const m = @max(@as(usize, 1), opts.memory);
    const s_hist = try allocator.alloc([]f32, m);
    defer {
        for (s_hist) |row| allocator.free(row);
        allocator.free(s_hist);
    }
    const y_hist = try allocator.alloc([]f32, m);
    defer {
        for (y_hist) |row| allocator.free(row);
        allocator.free(y_hist);
    }
    for (0..m) |k| {
        s_hist[k] = try allocator.alloc(f32, dim);
        y_hist[k] = try allocator.alloc(f32, dim);
    }
    const rho_hist = try allocator.alloc(f64, m);
    defer allocator.free(rho_hist);
    const alpha_arr = try allocator.alloc(f64, m);
    defer allocator.free(alpha_arr);

    const prev_pos = try allocator.alloc(f32, dim);
    defer allocator.free(prev_pos);
    const prev_grad = try allocator.alloc(f32, dim);
    defer allocator.free(prev_grad);
    const grad = try allocator.alloc(f32, dim);
    defer allocator.free(grad);
    const q = try allocator.alloc(f32, dim);
    defer allocator.free(q);
    const dr = try allocator.alloc(f32, dim);
    defer allocator.free(dr);

    var hist_count: usize = 0;
    var hist_head: usize = 0; // next write slot (ring buffer)
    const h0_base: f64 = 1.0 / @as(f64, @max(opts.alpha, 1.0));

    var res = try model.eval(atomic_numbers, pos, .{
        .total_charge = opts.total_charge,
        .spin_multiplicity = opts.spin_multiplicity,
        .compute_forces = true,
        .pbc = opts.pbc,
        .cell = opts.cell,
    });
    defer res.deinit();

    const initial_e = res.energy_ev;
    var cur_e = res.energy_ev;
    var cur_fmax = computeFmax(res.forces, opts.fixed_mask);
    const initial_fmax = cur_fmax;

    var converged = (cur_fmax <= opts.fmax);
    var steps_done: usize = 0;

    for (0..opts.max_steps) |step| {
        if (converged) break;

        // grad = -forces (masked to 0 for fixed atoms)
        for (0..n) |i| {
            const fixed = if (opts.fixed_mask) |fm| fm[i] else false;
            if (fixed) {
                grad[i * 3 + 0] = 0.0;
                grad[i * 3 + 1] = 0.0;
                grad[i * 3 + 2] = 0.0;
            } else {
                grad[i * 3 + 0] = -res.forces[i * 3 + 0];
                grad[i * 3 + 1] = -res.forces[i * 3 + 1];
                grad[i * 3 + 2] = -res.forces[i * 3 + 2];
            }
        }

        if (step > 0) {
            const s_slot = s_hist[hist_head];
            const y_slot = y_hist[hist_head];
            for (0..dim) |i| {
                s_slot[i] = pos[i] - prev_pos[i];
                y_slot[i] = grad[i] - prev_grad[i];
            }
            const sy = dot(s_slot, y_slot);
            if (sy > 1.0e-12) {
                rho_hist[hist_head] = 1.0 / sy;
                hist_head = (hist_head + 1) % m;
                if (hist_count < m) hist_count += 1;
            }
        }

        // Two-loop L-BFGS recursion: dr = -H * grad
        @memcpy(q, grad);
        var idx_list: [64]usize = undefined;
        const k_use = @min(hist_count, idx_list.len);
        for (0..k_use) |j| {
            const slot = (hist_head + m - 1 - j) % m;
            idx_list[j] = slot;
            const a = rho_hist[slot] * dot(s_hist[slot], q);
            alpha_arr[j] = a;
            const yv = y_hist[slot];
            for (0..dim) |i| q[i] -= @floatCast(a * @as(f64, yv[i]));
        }

        // Initial Hessian scaling H0
        var h0: f64 = h0_base;
        if (k_use > 0) {
            const newest = idx_list[0];
            const yy = dot(y_hist[newest], y_hist[newest]);
            const sy = dot(s_hist[newest], y_hist[newest]);
            if (yy > 1.0e-12 and sy > 0.0) {
                h0 = std.math.clamp(sy / yy, 1.0e-4, 1.0);
            }
        }
        for (0..dim) |i| dr[i] = @floatCast(h0 * @as(f64, q[i]));

        var j_rev: usize = k_use;
        while (j_rev > 0) {
            j_rev -= 1;
            const slot = idx_list[j_rev];
            const beta = rho_hist[slot] * dot(y_hist[slot], dr);
            const coeff = alpha_arr[j_rev] - beta;
            const sv = s_hist[slot];
            for (0..dim) |i| dr[i] += @floatCast(coeff * @as(f64, sv[i]));
        }

        // Descent direction: step = -dr (check descent; reset if uphill)
        var gd: f64 = 0.0;
        for (0..dim) |i| gd += @as(f64, grad[i]) * @as(f64, -dr[i]);
        if (gd >= 0.0) {
            // Reset L-BFGS history and take steepest descent step
            hist_count = 0;
            hist_head = 0;
            for (0..dim) |i| dr[i] = @floatCast(h0_base * @as(f64, grad[i]));
        }

        // Scale step so maximum single-atom displacement <= opts.max_step
        var max_disp: f32 = 0.0;
        for (0..n) |i| {
            const fixed = if (opts.fixed_mask) |fm| fm[i] else false;
            if (fixed) {
                dr[i * 3 + 0] = 0.0;
                dr[i * 3 + 1] = 0.0;
                dr[i * 3 + 2] = 0.0;
                continue;
            }
            const dx = -dr[i * 3 + 0];
            const dy = -dr[i * 3 + 1];
            const dz = -dr[i * 3 + 2];
            const d = @sqrt(dx * dx + dy * dy + dz * dz);
            if (d > max_disp) max_disp = d;
        }
        const scale: f32 = if (max_disp > opts.max_step) opts.max_step / max_disp else 1.0;

        @memcpy(prev_pos, pos);
        @memcpy(prev_grad, grad);
        for (0..dim) |i| pos[i] -= dr[i] * scale;

        res.deinit();
        res = try model.eval(atomic_numbers, pos, .{
            .total_charge = opts.total_charge,
            .spin_multiplicity = opts.spin_multiplicity,
            .compute_forces = true,
            .pbc = opts.pbc,
            .cell = opts.cell,
        });
        cur_e = res.energy_ev;
        cur_fmax = computeFmax(res.forces, opts.fixed_mask);
        steps_done = step + 1;
        if (opts.verbose) {
            std.debug.print("  step {d:3}: E = {d:.6} eV  fmax = {d:.4} eV/A  max_dr = {d:.4} A\n", .{
                steps_done, cur_e, cur_fmax, max_disp * scale,
            });
        }
        if (cur_fmax <= opts.fmax) converged = true;
    }

    return .{
        .allocator = allocator,
        .coords = pos,
        .initial_energy_ev = initial_e,
        .final_energy_ev = cur_e,
        .initial_fmax = initial_fmax,
        .final_fmax = cur_fmax,
        .steps = steps_done,
        .converged = converged,
    };
}
