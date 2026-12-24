//! Analytical edge basis functions, spherical harmonics (lmax=3), cutoff
//! envelope, charge/spin sinusoidal embeddings, ZBL pair repulsion, and their
//! exact analytical backward (VJP) derivatives for `orb-v3`.

const std = @import("std");

pub const sqrt3: f32 = @sqrt(3.0);
pub const sqrt5: f32 = @sqrt(5.0);
pub const sqrt7: f32 = @sqrt(7.0);
pub const sqrt5_6: f32 = @sqrt(5.0 / 6.0);
pub const sqrt3_8: f32 = @sqrt(3.0 / 8.0);
pub const half_sqrt3: f32 = @sqrt(3.0) * 0.5;
pub const two_pi: f32 = 2.0 * std.math.pi;

/// Polynomial cutoff envelope matching `orb_models.common.models.nn_util.get_cutoff` (`p = 4`).
/// Returns `(env, d_env/dr)`.
pub inline fn poly4Cutoff(r: f32, r_max: f32) struct { val: f32, deriv: f32 } {
    if (r >= r_max) return .{ .val = 0.0, .deriv = 0.0 };
    const inv_r = 1.0 / r_max;
    const x = r * inv_r;
    const x2 = x * x;
    const x3 = x2 * x;
    const x4 = x3 * x;
    const x5 = x4 * x;
    const x6 = x5 * x;
    const val = 1.0 - 15.0 * x4 + 24.0 * x5 - 10.0 * x6;
    const deriv = (-60.0 * x3 + 120.0 * x4 - 60.0 * x5) * inv_r;
    return .{ .val = val, .deriv = deriv };
}

/// Polynomial cutoff envelope used by `ZBLBasis` (`p = 6` default).
pub inline fn polyCutoffP(r: f32, r_max: f32, p: f32) struct { val: f32, deriv: f32 } {
    if (r >= r_max) return .{ .val = 0.0, .deriv = 0.0 };
    const inv_r = 1.0 / r_max;
    const x = r * inv_r;
    const xp_m1 = std.math.pow(f32, x, p - 1.0);
    const xp = xp_m1 * x;
    const xp_p1 = xp * x;
    const xp_p2 = xp_p1 * x;
    const c1 = (p + 1.0) * (p + 2.0) * 0.5;
    const c2 = p * (p + 2.0);
    const c3 = p * (p + 1.0) * 0.5;
    const val = 1.0 - c1 * xp + c2 * xp_p1 - c3 * xp_p2;
    const deriv = (-c1 * p * xp_m1 + c2 * (p + 1.0) * xp - c3 * (p + 2.0) * xp_p1) * inv_r;
    return .{ .val = val, .deriv = deriv };
}

/// Component-normalized real spherical harmonics up to `lmax = 3` (16 components),
/// matching `orb_models.common.models.angular.SphericalHarmonics(lmax=3, normalize=True, normalization="component")`.
pub fn sphericalHarmonicsL3(ux: f32, uy: f32, uz: f32, out: *[16]f32) void {
    // Unnormalized e3nn basis (l=0..3)
    const x2 = ux * ux;
    const y2 = uy * uy;
    const z2 = uz * uz;
    const x2z2 = x2 + z2;

    const sh2_0 = sqrt3 * ux * uz;
    const sh2_1 = sqrt3 * ux * uy;
    const sh2_2 = y2 - 0.5 * x2z2;
    const sh2_3 = sqrt3 * uy * uz;
    const sh2_4 = half_sqrt3 * (z2 - x2);

    const t_4y2_x2z2 = 4.0 * y2 - x2z2;

    const sh3_0 = sqrt5_6 * (sh2_0 * uz + sh2_4 * ux);
    const sh3_1 = sqrt5 * sh2_0 * uy;
    const sh3_2 = sqrt3_8 * t_4y2_x2z2 * ux;
    const sh3_3 = 0.5 * uy * (2.0 * y2 - 3.0 * x2z2);
    const sh3_4 = sqrt3_8 * uz * t_4y2_x2z2;
    const sh3_5 = sqrt5 * sh2_4 * uy;
    const sh3_6 = sqrt5_6 * (sh2_4 * uz - sh2_0 * ux);

    // Component normalization scales by sqrt(2*l + 1)
    out[0] = 1.0;

    out[1] = sqrt3 * ux;
    out[2] = sqrt3 * uy;
    out[3] = sqrt3 * uz;

    out[4] = sqrt5 * sh2_0;
    out[5] = sqrt5 * sh2_1;
    out[6] = sqrt5 * sh2_2;
    out[7] = sqrt5 * sh2_3;
    out[8] = sqrt5 * sh2_4;

    out[9] = sqrt7 * sh3_0;
    out[10] = sqrt7 * sh3_1;
    out[11] = sqrt7 * sh3_2;
    out[12] = sqrt7 * sh3_3;
    out[13] = sqrt7 * sh3_4;
    out[14] = sqrt7 * sh3_5;
    out[15] = sqrt7 * sh3_6;
}

/// Reverse-mode VJP through `sphericalHarmonicsL3(ux, uy, uz)`:
/// given `d_sh[0..15]`, returns `(d_ux, d_uy, d_uz)`.
pub fn sphericalHarmonicsL3Bwd(ux: f32, uy: f32, uz: f32, d_sh: *const [16]f32) [3]f32 {
    const x2 = ux * ux;
    const y2 = uy * uy;
    const z2 = uz * uz;
    const x2z2 = x2 + z2;

    const sh2_0 = sqrt3 * ux * uz;
    const sh2_4 = half_sqrt3 * (z2 - x2);
    const t = 4.0 * y2 - x2z2;

    var dux: f32 = 0.0;
    var duy: f32 = 0.0;
    var duz: f32 = 0.0;

    // l=1
    dux += d_sh[1] * sqrt3;
    duy += d_sh[2] * sqrt3;
    duz += d_sh[3] * sqrt3;

    // l=2 (cotangents in unnormalized basis)
    var d2_0 = d_sh[4] * sqrt5;
    const d2_1 = d_sh[5] * sqrt5;
    const d2_2 = d_sh[6] * sqrt5;
    const d2_3 = d_sh[7] * sqrt5;
    var d2_4 = d_sh[8] * sqrt5;

    // l=3 (cotangents in unnormalized basis)
    const d3_0 = d_sh[9] * sqrt7;
    const d3_1 = d_sh[10] * sqrt7;
    const d3_2 = d_sh[11] * sqrt7;
    const d3_3 = d_sh[12] * sqrt7;
    const d3_4 = d_sh[13] * sqrt7;
    const d3_5 = d_sh[14] * sqrt7;
    const d3_6 = d_sh[15] * sqrt7;

    // sh3_6 = sqrt5_6 * (sh2_4 * uz - sh2_0 * ux)
    {
        const g = d3_6 * sqrt5_6;
        d2_4 += g * uz;
        duz += g * sh2_4;
        d2_0 -= g * ux;
        dux -= g * sh2_0;
    }
    // sh3_5 = sqrt5 * sh2_4 * uy
    {
        const g = d3_5 * sqrt5;
        d2_4 += g * uy;
        duy += g * sh2_4;
    }
    // sh3_4 = sqrt3_8 * uz * (4y^2 - x^2 - z^2)
    {
        const g = d3_4 * sqrt3_8;
        duz += g * t;
        const dt = g * uz;
        duy += dt * (8.0 * uy);
        dux += dt * (-2.0 * ux);
        duz += dt * (-2.0 * uz);
    }
    // sh3_3 = 0.5 * uy * (2y^2 - 3(x^2 + z^2)) = y^3 - 1.5*y*(x^2+z^2)
    {
        duy += d3_3 * (3.0 * y2 - 1.5 * x2z2);
        dux += d3_3 * (-3.0 * uy * ux);
        duz += d3_3 * (-3.0 * uy * uz);
    }
    // sh3_2 = sqrt3_8 * (4y^2 - x^2 - z^2) * ux
    {
        const g = d3_2 * sqrt3_8;
        dux += g * t;
        const dt = g * ux;
        duy += dt * (8.0 * uy);
        dux += dt * (-2.0 * ux);
        duz += dt * (-2.0 * uz);
    }
    // sh3_1 = sqrt5 * sh2_0 * uy
    {
        const g = d3_1 * sqrt5;
        d2_0 += g * uy;
        duy += g * sh2_0;
    }
    // sh3_0 = sqrt5_6 * (sh2_0 * uz + sh2_4 * ux)
    {
        const g = d3_0 * sqrt5_6;
        d2_0 += g * uz;
        duz += g * sh2_0;
        d2_4 += g * ux;
        dux += g * sh2_4;
    }

    // Backprop l=2
    // sh2_4 = half_sqrt3 * (z^2 - x^2)
    duz += d2_4 * (2.0 * half_sqrt3 * uz);
    dux -= d2_4 * (2.0 * half_sqrt3 * ux);
    // sh2_3 = sqrt3 * y * z
    duy += d2_3 * (sqrt3 * uz);
    duz += d2_3 * (sqrt3 * uy);
    // sh2_2 = y^2 - 0.5 * (x^2 + z^2)
    duy += d2_2 * (2.0 * uy);
    dux -= d2_2 * ux;
    duz -= d2_2 * uz;
    // sh2_1 = sqrt3 * x * y
    dux += d2_1 * (sqrt3 * uy);
    duy += d2_1 * (sqrt3 * ux);
    // sh2_0 = sqrt3 * x * z
    dux += d2_0 * (sqrt3 * uz);
    duz += d2_0 * (sqrt3 * ux);

    return .{ dux, duy, duz };
}

/// SiLU activation and derivative.
pub inline fn silu(x: f32) f32 {
    const s = 1.0 / (1.0 + @exp(-x));
    return x * s;
}

pub inline fn siluBwd(x: f32, dy: f32) f32 {
    const s = 1.0 / (1.0 + @exp(-x));
    return dy * s * (1.0 + x * (1.0 - s));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Compute `ChargeSpinConditioner` embedding (`[latent_dim]`).
/// First half: charge (`sin`, `cos`); second half: spin (`sin`, `cos`, zeroed if `spin == 0`).
pub fn chargeSpinEmbed(
    charge: f32,
    spin: f32,
    w_charge: []const f32,
    w_spin: []const f32,
    out: []f32,
) void {
    const q_len = w_charge.len; // 64 for latent_dim=256
    std.debug.assert(w_spin.len == q_len and out.len == q_len * 4);
    for (0..q_len) |i| {
        const arg = charge * w_charge[i] * two_pi;
        out[i] = @sin(arg);
        out[q_len + i] = @cos(arg);
    }
    const base = q_len * 2;
    if (spin == 0.0) {
        @memset(out[base .. base + q_len * 2], 0.0);
    } else {
        for (0..q_len) |i| {
            const arg = spin * w_spin[i] * two_pi;
            out[base + i] = @sin(arg);
            out[base + q_len + i] = @cos(arg);
        }
    }
}

/// ZBL repulsive energy and optional forces matching `orb_models.forcefield.models.pair_repulsion.ZBLBasis`.
/// `z_index_offset = 1` reproduces upstream `Z_u = argmax(one_hot(Z)) + 1`.
pub fn computeZbl(
    atomic_numbers: []const u8,
    senders: []const u32,
    receivers: []const u32,
    vectors: []const f32,
    distances: []const f32,
    covalent_radii: []const f32,
    p: f32,
    a_exp: f32,
    a_prefactor: f32,
    z_index_offset: u8,
    mean_aggregate: bool,
    forces_out: ?[]f32,
) f64 {
    const c_coef = [4]f32{ 0.1818, 0.5099, 0.2802, 0.02817 };
    const d_coef = [4]f32{ 3.2, 0.9423, 0.4028, 0.2016 };
    const n_nodes = atomic_numbers.len;
    const inv_n: f64 = if (mean_aggregate and n_nodes > 0) 1.0 / @as(f64, @floatFromInt(n_nodes)) else 1.0;
    const inv_n_f32: f32 = @floatCast(inv_n);

    var total_e: f64 = 0.0;
    for (0..senders.len) |e| {
        const s = senders[e];
        const r = receivers[e];
        const zu_idx = @min(@as(usize, atomic_numbers[s]) + z_index_offset, covalent_radii.len - 1);
        const zv_idx = @min(@as(usize, atomic_numbers[r]) + z_index_offset, covalent_radii.len - 1);
        const zu_f: f32 = @floatFromInt(zu_idx);
        const zv_f: f32 = @floatFromInt(zv_idx);
        const r_max = covalent_radii[zu_idx] + covalent_radii[zv_idx];
        const dist = distances[e];
        if (dist >= r_max or dist <= 1.0e-12) continue;

        const a = a_prefactor * 0.529 / (std.math.pow(f32, zu_f, a_exp) + std.math.pow(f32, zv_f, a_exp));
        const r_over_a = dist / a;

        var phi: f32 = 0.0;
        var dphi_dr_over_a: f32 = 0.0;
        inline for (0..4) |m| {
            const ex = @exp(-d_coef[m] * r_over_a);
            phi += c_coef[m] * ex;
            dphi_dr_over_a -= d_coef[m] * c_coef[m] * ex;
        }
        const coul = 14.3996 * zu_f * zv_f / dist;
        const v_raw = coul * phi;
        const cut = polyCutoffP(dist, r_max, p);
        const e_edge = 0.5 * v_raw * cut.val;
        total_e += @as(f64, e_edge);

        if (forces_out) |f| {
            const dphi_dr = dphi_dr_over_a / a;
            const dv_dr_raw = -coul / dist * phi + coul * dphi_dr;
            const dv_dr = 0.5 * (dv_dr_raw * cut.val + v_raw * cut.deriv);
            const f_mag = -dv_dr * inv_n_f32;
            const inv_d = 1.0 / dist;
            const fx = f_mag * vectors[e * 3 + 0] * inv_d;
            const fy = f_mag * vectors[e * 3 + 1] * inv_d;
            const fz = f_mag * vectors[e * 3 + 2] * inv_d;
            f[s * 3 + 0] -= fx;
            f[s * 3 + 1] -= fy;
            f[s * 3 + 2] -= fz;
            f[r * 3 + 0] += fx;
            f[r * 3 + 1] += fy;
            f[r * 3 + 2] += fz;
        }
    }
    return total_e * inv_n;
}

/// Remove net force (mean) and optionally net torque (for non-PBC systems),
/// matching `orb_models.forcefield.models.forcefield_utils.maybe_remove_net_force_and_torque`.
pub fn removeNetForceAndTorque(
    coords: []const f32,
    forces: []f32,
    remove_mean: bool,
    remove_torque: bool,
) void {
    const n = coords.len / 3;
    if (n == 0) return;

    if (remove_mean) {
        var mx: f64 = 0.0;
        var my: f64 = 0.0;
        var mz: f64 = 0.0;
        for (0..n) |i| {
            mx += forces[i * 3 + 0];
            my += forces[i * 3 + 1];
            mz += forces[i * 3 + 2];
        }
        const inv_n = 1.0 / @as(f64, @floatFromInt(n));
        const fx_m: f32 = @floatCast(mx * inv_n);
        const fy_m: f32 = @floatCast(my * inv_n);
        const fz_m: f32 = @floatCast(mz * inv_n);
        for (0..n) |i| {
            forces[i * 3 + 0] -= fx_m;
            forces[i * 3 + 1] -= fy_m;
            forces[i * 3 + 2] -= fz_m;
        }
    }

    if (!remove_torque or n <= 1) return;

    var cx: f64 = 0.0;
    var cy: f64 = 0.0;
    var cz: f64 = 0.0;
    for (0..n) |i| {
        cx += coords[i * 3 + 0];
        cy += coords[i * 3 + 1];
        cz += coords[i * 3 + 2];
    }
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;

    // Net torque tau = sum r_i x f_i, scalar s = sum ||r_i||^2, matrix S = sum r_i r_i^T
    var tau = [3]f64{ 0, 0, 0 };
    var s: f64 = 0.0;
    var S = [3][3]f64{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..n) |i| {
        const rx = @as(f64, coords[i * 3 + 0]) - cx;
        const ry = @as(f64, coords[i * 3 + 1]) - cy;
        const rz = @as(f64, coords[i * 3 + 2]) - cz;
        const fx: f64 = forces[i * 3 + 0];
        const fy: f64 = forces[i * 3 + 1];
        const fz: f64 = forces[i * 3 + 2];
        tau[0] += ry * fz - rz * fy;
        tau[1] += rz * fx - rx * fz;
        tau[2] += rx * fy - ry * fx;
        s += rx * rx + ry * ry + rz * rz;
        S[0][0] += rx * rx;
        S[0][1] += rx * ry;
        S[0][2] += rx * rz;
        S[1][0] += ry * rx;
        S[1][1] += ry * ry;
        S[1][2] += ry * rz;
        S[2][0] += rz * rx;
        S[2][1] += rz * ry;
        S[2][2] += rz * rz;
    }
    var M = S;
    M[0][0] -= s;
    M[1][1] -= s;
    M[2][2] -= s;
    const b = [3]f64{ -tau[0], -tau[1], -tau[2] };
    const mu = solveSymmetric3x3OrPinv(M, b);

    for (0..n) |i| {
        const rx = @as(f64, coords[i * 3 + 0]) - cx;
        const ry = @as(f64, coords[i * 3 + 1]) - cy;
        const rz = @as(f64, coords[i * 3 + 2]) - cz;
        // forces_delta = r x mu
        forces[i * 3 + 0] += @floatCast(ry * mu[2] - rz * mu[1]);
        forces[i * 3 + 1] += @floatCast(rz * mu[0] - rx * mu[2]);
        forces[i * 3 + 2] += @floatCast(rx * mu[1] - ry * mu[0]);
    }
}

fn solveSymmetric3x3OrPinv(A: [3][3]f64, b: [3]f64) [3]f64 {
    const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
        A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
        A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (@abs(det) > 1.0e-12) {
        const inv_det = 1.0 / det;
        const inv = [3][3]f64{
            .{
                (A[1][1] * A[2][2] - A[1][2] * A[2][1]) * inv_det,
                (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * inv_det,
                (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * inv_det,
            },
            .{
                (A[1][2] * A[2][0] - A[1][0] * A[2][2]) * inv_det,
                (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * inv_det,
                (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * inv_det,
            },
            .{
                (A[1][0] * A[2][1] - A[1][1] * A[2][0]) * inv_det,
                (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * inv_det,
                (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * inv_det,
            },
        };
        return .{
            inv[0][0] * b[0] + inv[0][1] * b[1] + inv[0][2] * b[2],
            inv[1][0] * b[0] + inv[1][1] * b[1] + inv[1][2] * b[2],
            inv[2][0] * b[0] + inv[2][1] * b[1] + inv[2][2] * b[2],
        };
    }
    // Singular (e.g., collinear diatomic): damped least-squares / Jacobi pseudoinverse
    var Ad = A;
    const reg = 1.0e-12;
    Ad[0][0] += reg;
    Ad[1][1] += reg;
    Ad[2][2] += reg;
    // Project out nullspace via simple SVD/Jacobi eigendecomposition (3x3 symmetric)
    var V = [3][3]f64{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    var D = A;
    for (0..32) |_| {
        var p: usize = 0;
        var q: usize = 1;
        var mx = @abs(D[0][1]);
        if (@abs(D[0][2]) > mx) {
            mx = @abs(D[0][2]);
            p = 0;
            q = 2;
        }
        if (@abs(D[1][2]) > mx) {
            mx = @abs(D[1][2]);
            p = 1;
            q = 2;
        }
        if (mx < 1.0e-15) break;
        const app = D[p][p];
        const aqq = D[q][q];
        const apq = D[p][q];
        const phi = 0.5 * std.math.atan2(2.0 * apq, aqq - app);
        const c = @cos(phi);
        const s = @sin(phi);
        for (0..3) |i| {
            if (i != p and i != q) {
                const dip = D[i][p];
                const diq = D[i][q];
                D[i][p] = c * dip - s * diq;
                D[p][i] = D[i][p];
                D[i][q] = s * dip + c * diq;
                D[q][i] = D[i][q];
            }
        }
        D[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        D[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        D[p][q] = 0.0;
        D[q][p] = 0.0;
        for (0..3) |i| {
            const vip = V[i][p];
            const viq = V[i][q];
            V[i][p] = c * vip - s * viq;
            V[i][q] = s * vip + c * viq;
        }
    }
    var max_eig: f64 = 0.0;
    for (0..3) |k| max_eig = @max(max_eig, @abs(D[k][k]));
    const tol = max_eig * 1.0e-10;
    var x = [3]f64{ 0, 0, 0 };
    for (0..3) |k| {
        const lam = D[k][k];
        if (@abs(lam) <= tol) continue;
        const dot_vb = V[0][k] * b[0] + V[1][k] * b[1] + V[2][k] * b[2];
        const coeff = dot_vb / lam;
        x[0] += coeff * V[0][k];
        x[1] += coeff * V[1][k];
        x[2] += coeff * V[2][k];
    }
    return x;
}

test "sphericalHarmonicsL3 analytical VJP matches central finite differences" {
    const u = [3]f32{ 0.37, -0.61, 0.70 };
    var d_sh: [16]f32 = undefined;
    for (0..16) |i| d_sh[i] = @as(f32, @floatFromInt(i)) * 0.13 - 0.8;

    const grad = sphericalHarmonicsL3Bwd(u[0], u[1], u[2], &d_sh);
    const eps: f32 = 1.0e-3;
    for (0..3) |c| {
        var up = u;
        var um = u;
        up[c] += eps;
        um[c] -= eps;
        var sp: [16]f32 = undefined;
        var sm: [16]f32 = undefined;
        sphericalHarmonicsL3(up[0], up[1], up[2], &sp);
        sphericalHarmonicsL3(um[0], um[1], um[2], &sm);
        var fd: f32 = 0.0;
        for (0..16) |i| fd += d_sh[i] * (sp[i] - sm[i]) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, grad[c], 1.0e-3);
    }
}

test "poly4Cutoff analytical derivative matches finite differences" {
    const r: f32 = 3.7;
    const r_max: f32 = 6.0;
    const res = poly4Cutoff(r, r_max);
    const eps: f32 = 1.0e-3;
    const fd = (poly4Cutoff(r + eps, r_max).val - poly4Cutoff(r - eps, r_max).val) / (2.0 * eps);
    try std.testing.expectApproxEqAbs(fd, res.deriv, 1.0e-4);
    try std.testing.expectEqual(@as(f32, 0.0), poly4Cutoff(6.0, 6.0).val);
}

test "removeNetForceAndTorque zeroes net force and torque" {
    const coords = [_]f32{ 0, 0, 0, 1.2, 0.3, -0.4, -0.5, 1.1, 0.8, 0.2, -0.9, 1.3 };
    var forces = [_]f32{ 0.3, -0.2, 0.5, -0.7, 0.9, -0.1, 0.2, 0.4, -0.6, 0.1, -0.3, 0.2 };
    removeNetForceAndTorque(&coords, &forces, true, true);
    var sum = [3]f32{ 0, 0, 0 };
    var com = [3]f32{ 0, 0, 0 };
    for (0..4) |i| {
        for (0..3) |c| {
            sum[c] += forces[i * 3 + c];
            com[c] += coords[i * 3 + c] * 0.25;
        }
    }
    for (0..3) |c| try std.testing.expectApproxEqAbs(@as(f32, 0.0), sum[c], 1e-5);
    var tau = [3]f32{ 0, 0, 0 };
    for (0..4) |i| {
        const rx = coords[i * 3 + 0] - com[0];
        const ry = coords[i * 3 + 1] - com[1];
        const rz = coords[i * 3 + 2] - com[2];
        const fx = forces[i * 3 + 0];
        const fy = forces[i * 3 + 1];
        const fz = forces[i * 3 + 2];
        tau[0] += ry * fz - rz * fy;
        tau[1] += rz * fx - rx * fz;
        tau[2] += rx * fy - ry * fx;
    }
    for (0..3) |c| try std.testing.expectApproxEqAbs(@as(f32, 0.0), tau[c], 1e-5);
}
