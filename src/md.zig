//! Pure-Zig Molecular Dynamics engine for `zmlip` supporting:
//! - **NVE** (Velocity-Verlet symplectic integrator)
//! - **NVT** (BAOAB Langevin thermostat, Leimkuhler & Matthews 2013)
//!
//! Units:
//! - Positions: Å
//! - Time / dt: fs
//! - Velocities: Å / fs
//! - Energy: eV
//! - Forces: eV / Å
//! - Mass: amu (Da) via `zchem.element.get(Z).mass`

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const orb = @import("orb.zig");

/// `(Å/fs²) / (eV / (Å · amu))`
pub const accel_factor: f64 = 0.009648533212331002;
/// `1 / accel_factor`, converting `amu · (Å/fs)²` -> `eV`
pub const ke_factor: f64 = 1.0 / accel_factor;
/// Boltzmann constant in `eV / K`
pub const k_b_ev_k: f64 = 8.617333262145179e-5;

pub const Ensemble = enum {
    nve,
    nvt,
};

pub const Options = struct {
    ensemble: Ensemble = .nvt,
    dt_fs: f64 = 0.5,
    steps: usize = 200,
    temp_k: f64 = 300.0,
    /// Langevin friction coefficient `gamma` in `1 / fs` (0.01/fs = 10/ps).
    friction_inv_fs: f64 = 0.01,
    sample_every: usize = 1,
    seed: u64 = 42,
    total_charge: f32 = 0.0,
    spin_multiplicity: f32 = 1.0,
    fixed_mask: ?[]const bool = null,
    init_temp_k: ?f64 = null,
    pbc: [3]bool = .{ false, false, false },
    cell: [9]f64 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};

pub const FrameStat = struct {
    step: usize,
    time_fs: f64,
    e_pot_ev: f64,
    e_kin_ev: f64,
    e_tot_ev: f64,
    temp_k: f64,
};

pub const Result = struct {
    allocator: Allocator,
    coords: []f32,
    stats: []FrameStat,
    initial_e_tot_ev: f64,
    final_e_tot_ev: f64,
    max_abs_drift_ev_per_atom: f64,
    mean_temp_k: f64,
    elapsed_ms: f64,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.stats);
        self.allocator.free(self.coords);
        self.* = undefined;
    }
};

fn computeKe(masses: []const f64, vel: []const f64, fixed_mask: ?[]const bool) f64 {
    const n = masses.len;
    var sum: f64 = 0.0;
    for (0..n) |i| {
        if (fixed_mask) |fm| {
            if (fm[i]) continue;
        }
        const vx = vel[i * 3 + 0];
        const vy = vel[i * 3 + 1];
        const vz = vel[i * 3 + 2];
        sum += masses[i] * (vx * vx + vy * vy + vz * vz);
    }
    return 0.5 * ke_factor * sum;
}

fn computeTemp(ke_ev: f64, dof: usize) f64 {
    if (dof == 0) return 0.0;
    return (2.0 * ke_ev) / (@as(f64, @floatFromInt(dof)) * k_b_ev_k);
}

fn boxMuller(rng: std.Random) f64 {
    const r1 = @max(rng.float(f64), 1.0e-15);
    const r2 = rng.float(f64);
    return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
}

fn appendXyzFrame(
    w: *std.Io.Writer,
    atomic_numbers: []const u8,
    pos: []const f64,
    stat: FrameStat,
) !void {
    try w.print(
        "{d}\nt={d:.2} fs step={d} Epot={d:.6} Ekin={d:.6} Etot={d:.6} T={d:.2} K\n",
        .{ atomic_numbers.len, stat.time_fs, stat.step, stat.e_pot_ev, stat.e_kin_ev, stat.e_tot_ev, stat.temp_k },
    );
    for (atomic_numbers, 0..) |z, i| {
        const sym = zchem.element.get(z).symbol;
        try w.print("{s:<3} {d:14.6} {d:14.6} {d:14.6}\n", .{
            sym,
            pos[i * 3 + 0],
            pos[i * 3 + 1],
            pos[i * 3 + 2],
        });
    }
}

/// Run NVE (Velocity-Verlet) or NVT (BAOAB Langevin) MD using any `zmlip` model
/// exposing `eval(atomic_numbers, coords, EvalOptions) !EvalResult`.
pub fn run(
    allocator: Allocator,
    io: std.Io,
    model: anytype,
    atomic_numbers: []const u8,
    init_coords: []const f32,
    opts: Options,
    traj_path: ?[]const u8,
) !Result {
    var timer_io: std.Io.Threaded = .init_single_threaded;
    const t0 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();

    const n = atomic_numbers.len;
    const dim = n * 3;
    if (init_coords.len != dim) return error.ShapeMismatch;
    if (opts.fixed_mask) |fm| {
        if (fm.len != n) return error.ShapeMismatch;
    }

    const masses = try allocator.alloc(f64, n);
    defer allocator.free(masses);
    const inv_masses = try allocator.alloc(f64, n);
    defer allocator.free(inv_masses);
    var n_free: usize = 0;
    for (atomic_numbers, 0..) |z, i| {
        const m = @max(zchem.element.get(z).mass, 1.0);
        masses[i] = m;
        inv_masses[i] = 1.0 / m;
        if (opts.fixed_mask) |fm| {
            if (!fm[i]) n_free += 1;
        } else {
            n_free += 1;
        }
    }
    const has_fixed = (n_free < n);
    const dof: usize = if (n_free == 0) 0 else if (!has_fixed and n_free > 1) 3 * n_free - 3 else 3 * n_free;

    // Double-precision positions/velocities/accelerations for symplectic stability!
    const pos64 = try allocator.alloc(f64, dim);
    defer allocator.free(pos64);
    const pos32 = try allocator.alloc(f32, dim);
    errdefer allocator.free(pos32);
    const vel = try allocator.alloc(f64, dim);
    defer allocator.free(vel);
    const acc = try allocator.alloc(f64, dim);
    defer allocator.free(acc);
    for (0..dim) |i| {
        pos64[i] = init_coords[i];
        pos32[i] = init_coords[i];
    }

    // Initialize velocities from Maxwell-Boltzmann distribution
    var prng = std.Random.DefaultPrng.init(opts.seed);
    const rng = prng.random();
    const t_init = opts.init_temp_k orelse opts.temp_k;
    @memset(vel, 0.0);
    if (t_init > 0.0 and n_free > 0) {
        for (0..n) |i| {
            if (opts.fixed_mask) |fm| {
                if (fm[i]) continue;
            }
            const sigma = @sqrt(k_b_ev_k * t_init * accel_factor * inv_masses[i]);
            vel[i * 3 + 0] = sigma * boxMuller(rng);
            vel[i * 3 + 1] = sigma * boxMuller(rng);
            vel[i * 3 + 2] = sigma * boxMuller(rng);
        }
        // Remove net COM momentum if no atoms are fixed
        if (!has_fixed) {
            var px: f64 = 0.0;
            var py: f64 = 0.0;
            var pz: f64 = 0.0;
            var m_tot: f64 = 0.0;
            for (0..n) |i| {
                px += masses[i] * vel[i * 3 + 0];
                py += masses[i] * vel[i * 3 + 1];
                pz += masses[i] * vel[i * 3 + 2];
                m_tot += masses[i];
            }
            if (m_tot > 0.0) {
                const vcx = px / m_tot;
                const vcy = py / m_tot;
                const vcz = pz / m_tot;
                for (0..n) |i| {
                    vel[i * 3 + 0] -= vcx;
                    vel[i * 3 + 1] -= vcy;
                    vel[i * 3 + 2] -= vcz;
                }
            }
        }
        // Rescale to exact target initial temperature
        const ke0 = computeKe(masses, vel, opts.fixed_mask);
        const cur_t = computeTemp(ke0, dof);
        if (cur_t > 1.0e-12) {
            const s = @sqrt(t_init / cur_t);
            for (0..dim) |i| vel[i] *= s;
        }
    }

    // Optional trajectory writer (accumulate in memory then flush once cleanly)
    var traj_buf: std.Io.Writer.Allocating = .init(allocator);
    defer traj_buf.deinit();

    // Initial force evaluation
    var ev0 = try model.eval(atomic_numbers, pos32, .{
        .total_charge = opts.total_charge,
        .spin_multiplicity = opts.spin_multiplicity,
        .compute_forces = true,
        .pbc = opts.pbc,
        .cell = opts.cell,
    });
    var e_pot = ev0.energy_ev;
    for (0..n) |i| {
        const fixed = if (opts.fixed_mask) |fm| fm[i] else false;
        const scale = if (fixed) 0.0 else accel_factor * inv_masses[i];
        acc[i * 3 + 0] = @as(f64, ev0.forces[i * 3 + 0]) * scale;
        acc[i * 3 + 1] = @as(f64, ev0.forces[i * 3 + 1]) * scale;
        acc[i * 3 + 2] = @as(f64, ev0.forces[i * 3 + 2]) * scale;
    }
    ev0.deinit();

    var stats: std.ArrayList(FrameStat) = .empty;
    errdefer stats.deinit(allocator);

    const ke_init = computeKe(masses, vel, opts.fixed_mask);
    const e_tot_init = e_pot + ke_init;
    const s0: FrameStat = .{
        .step = 0,
        .time_fs = 0.0,
        .e_pot_ev = e_pot,
        .e_kin_ev = ke_init,
        .e_tot_ev = e_tot_init,
        .temp_k = computeTemp(ke_init, dof),
    };
    try stats.append(allocator, s0);
    if (traj_path != null) try appendXyzFrame(&traj_buf.writer, atomic_numbers, pos64, s0);

    const dt = opts.dt_fs;
    const half_dt = 0.5 * dt;
    const c1 = @exp(-opts.friction_inv_fs * dt);
    const c2_base = @sqrt(@max(1.0 - c1 * c1, 0.0) * k_b_ev_k * opts.temp_k * accel_factor);

    var max_drift: f64 = 0.0;
    var temp_sum: f64 = s0.temp_k;
    var temp_cnt: usize = 1;
    const sample_every = @max(@as(usize, 1), opts.sample_every);

    for (1..opts.steps + 1) |step| {
        if (opts.ensemble == .nve) {
            // Velocity-Verlet
            for (0..n) |i| {
                if (opts.fixed_mask) |fm| {
                    if (fm[i]) continue;
                }
                inline for (0..3) |d| {
                    const idx = i * 3 + d;
                    vel[idx] += half_dt * acc[idx];
                    pos64[idx] += dt * vel[idx];
                }
            }
        } else {
            // BAOAB Langevin
            for (0..n) |i| {
                if (opts.fixed_mask) |fm| {
                    if (fm[i]) continue;
                }
                const sigma_i = c2_base * @sqrt(inv_masses[i]);
                inline for (0..3) |d| {
                    const idx = i * 3 + d;
                    vel[idx] += half_dt * acc[idx]; // B
                    pos64[idx] += half_dt * vel[idx]; // A
                    vel[idx] = c1 * vel[idx] + sigma_i * boxMuller(rng); // O
                    pos64[idx] += half_dt * vel[idx]; // A
                }
            }
        }

        for (0..dim) |i| pos32[i] = @floatCast(pos64[i]);
        var ev = try model.eval(atomic_numbers, pos32, .{
            .total_charge = opts.total_charge,
            .spin_multiplicity = opts.spin_multiplicity,
            .compute_forces = true,
            .pbc = opts.pbc,
            .cell = opts.cell,
        });
        e_pot = ev.energy_ev;
        for (0..n) |i| {
            const fixed = if (opts.fixed_mask) |fm| fm[i] else false;
            const scale = if (fixed) 0.0 else accel_factor * inv_masses[i];
            inline for (0..3) |d| {
                const idx = i * 3 + d;
                acc[idx] = @as(f64, ev.forces[idx]) * scale;
                if (!fixed) vel[idx] += half_dt * acc[idx]; // B
            }
        }
        ev.deinit();

        const ke = computeKe(masses, vel, opts.fixed_mask);
        const e_tot = e_pot + ke;
        const temp = computeTemp(ke, dof);
        const drift_per_atom = if (n_free > 0) @abs(e_tot - e_tot_init) / @as(f64, @floatFromInt(n_free)) else 0.0;
        if (drift_per_atom > max_drift) max_drift = drift_per_atom;
        temp_sum += temp;
        temp_cnt += 1;

        if (step % sample_every == 0 or step == opts.steps) {
            const st: FrameStat = .{
                .step = step,
                .time_fs = @as(f64, @floatFromInt(step)) * dt,
                .e_pot_ev = e_pot,
                .e_kin_ev = ke,
                .e_tot_ev = e_tot,
                .temp_k = temp,
            };
            try stats.append(allocator, st);
            if (traj_path != null) try appendXyzFrame(&traj_buf.writer, atomic_numbers, pos64, st);
        }
    }

    if (traj_path) |tp| {
        const bytes = try traj_buf.toOwnedSlice();
        defer allocator.free(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tp, .data = bytes });
    }

    const last_e = stats.items[stats.items.len - 1].e_tot_ev;
    const t1 = std.Io.Clock.awake.now(timer_io.io()).toNanoseconds();
    return .{
        .allocator = allocator,
        .coords = pos32,
        .stats = try stats.toOwnedSlice(allocator),
        .initial_e_tot_ev = e_tot_init,
        .final_e_tot_ev = last_e,
        .max_abs_drift_ev_per_atom = max_drift,
        .mean_temp_k = temp_sum / @as(f64, @floatFromInt(temp_cnt)),
        .elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1.0e6,
    };
}

test "NVE Velocity-Verlet conserves energy on harmonic dimer" {
    const Dummy = struct {
        fn eval(_: @This(), _: []const u8, coords: []const f32, _: orb.EvalOptions) !orb.EvalResult {
            const dx: f64 = coords[3] - coords[0];
            const dy: f64 = coords[4] - coords[1];
            const dz: f64 = coords[5] - coords[2];
            const r = @sqrt(dx * dx + dy * dy + dz * dz);
            const k: f64 = 20.0;
            const r0: f64 = 1.0;
            const dr = r - r0;
            const e = 0.5 * k * dr * dr;
            const f = try std.testing.allocator.alloc(f32, 6);
            const fmag = -k * dr / r;
            f[0] = @floatCast(-fmag * dx);
            f[1] = @floatCast(-fmag * dy);
            f[2] = @floatCast(-fmag * dz);
            f[3] = @floatCast(fmag * dx);
            f[4] = @floatCast(fmag * dy);
            f[5] = @floatCast(fmag * dz);
            return .{
                .allocator = std.testing.allocator,
                .energy_ev = e,
                .interaction_energy_ev = e,
                .reference_energy_ev = 0.0,
                .zbl_energy_ev = 0.0,
                .forces = f,
                .confidence = &.{},
                .n_edges = 2,
                .elapsed_ms = 0.0,
            };
        }
    };
    const zs = [_]u8{ 6, 6 };
    const cs = [_]f32{ 0.0, 0.0, 0.0, 1.08, 0.0, 0.0 };
    var res = try run(std.testing.allocator, std.testing.io, Dummy{}, &zs, &cs, .{
        .ensemble = .nve,
        .dt_fs = 0.25,
        .steps = 200,
        .temp_k = 300.0,
    }, null);
    defer res.deinit();
    try std.testing.expect(res.max_abs_drift_ev_per_atom < 5.0e-4);
}
