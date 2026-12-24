//! Protonation helpers for `zmlip` (`--protonate`):
//! - Receptor mmCIF/PDB structures are protonated by spawning the `zhyd` binary
//!   (auto-detected via `--zhyd <path>`, `../zhyd/zig-out/bin/zhyd`, relative to the
//!   `zmlip` executable, or `PATH`) and reading its versioned `--state-json` report
//!   so per-residue formal charges propagate into OMol25 / AIMNet2.
//! - Ligand SDF/MOL structures are protonated in-process via `zchem.hydrogens.addHsWithCoords`,
//!   preserving formal charges inferred by `zchem` sanitization.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const sio = @import("structure_io.zig");

pub const Options = struct {
    ph: f32 = 7.4,
    zhyd_path: ?[]const u8 = null,
    ligand_sdf: ?[]const u8 = null,
};

pub const Result = struct {
    structure: sio.Structure,
    n_hydrogens_added: usize,
    n_charged_sites: usize,
    total_formal_charge: i32,
};

pub fn resolveZhydPath(allocator: Allocator, io: std.Io, explicit: ?[]const u8) ![]u8 {
    if (explicit) |p| {
        if (pathAccessible(io, p)) return allocator.dupe(u8, p);
        return error.ZhydNotFound;
    }

    // Check common sibling repo locations relative to cwd.
    const candidates = [_][]const u8{
        "../zhyd/zig-out/bin/zhyd",
        "../../zhyd/zig-out/bin/zhyd",
    };
    for (candidates) |c| {
        if (pathAccessible(io, c)) return allocator.dupe(u8, c);
    }

    // Check sibling of executable (`<dir>/../../../zhyd/zig-out/bin/zhyd`).
    var exe_buf: [4096]u8 = undefined;
    if (std.process.executableDirPath(io, &exe_buf)) |exe_len| {
        const exe_dir = exe_buf[0..exe_len];
        const rel = try std.fs.path.join(allocator, &.{ exe_dir, "..", "..", "..", "zhyd", "zig-out", "bin", "zhyd" });
        if (pathAccessible(io, rel)) return rel;
        allocator.free(rel);
    } else |_| {}

    // Fall back to `zhyd` on PATH (let std.process.run resolve it).
    return allocator.dupe(u8, "zhyd");
}

fn pathAccessible(io: std.Io, path: []const u8) bool {
    if (std.fs.path.isAbsolute(path)) {
        std.Io.Dir.accessAbsolute(io, path, .{}) catch return false;
        return true;
    }
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Read an SDF/MOL file, optionally ionize acidic/basic sites at `ph_opt` via
/// `zchem.protonation.Model.findSites` (preserving 3D coordinates), and add
/// explicit hydrogens via `zchem.hydrogens.addHsWithCoords`.
pub fn loadProtonatedSdf(allocator: Allocator, io: std.Io, path: []const u8, comp_id: []const u8, chain_id: []const u8) !sio.Structure {
    return loadProtonatedSdfAtPh(allocator, io, path, comp_id, chain_id, null);
}

pub fn loadProtonatedSdfAtPh(allocator: Allocator, io: std.Io, path: []const u8, comp_id: []const u8, chain_id: []const u8, ph_opt: ?f32) !sio.Structure {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);
    return parseSdfWithHsAtPh(allocator, raw, comp_id, chain_id, ph_opt);
}

pub fn parseSdfWithHs(allocator: Allocator, text: []const u8, comp_id: []const u8, chain_id: []const u8) !sio.Structure {
    return parseSdfWithHsAtPh(allocator, text, comp_id, chain_id, null);
}

pub fn parseSdfWithHsAtPh(allocator: Allocator, text: []const u8, comp_id: []const u8, chain_id: []const u8, ph_opt: ?f32) !sio.Structure {
    var mol = zchem.parseMolfile(allocator, text, .{ .sanitize = true, .remove_hs = false }) catch
        try zchem.parseMolfile(allocator, text, .{ .sanitize = false, .remove_hs = false });
    defer mol.deinit();

    if (mol.coords == null) return error.NoCoordinates;
    if (ph_opt) |ph| {
        ionizeMolAtPh(allocator, &mol, @floatCast(ph)) catch {};
    }
    try zchem.hydrogens.addHsWithCoords(&mol);

    const coords = mol.coords orelse return error.NoCoordinates;
    const atoms = try allocator.alloc(sio.Atom, mol.atoms.items.len);
    for (mol.atoms.items, 0..) |a, i| {
        const sym = zchem.element.get(a.atomic_num).symbol;
        const c = coords[i];
        atoms[i] = sio.makeAtomPublic(true, a.atomic_num, a.formal_charge, sym, comp_id, chain_id, 1, ' ', .{
            @floatCast(c[0]),
            @floatCast(c[1]),
            @floatCast(c[2]),
        });
    }
    return .{ .allocator = allocator, .atoms = atoms };
}

/// Apply pH-dependent ligand ionization directly to a 3D `zchem.Mol` using
/// Dimorphite-DL pKa rules from `zchem.protonation.Model.findSites`, preserving
/// all heavy-atom 3D coordinates before explicit H placement.
fn ionizeMolAtPh(allocator: Allocator, mol: *zchem.Mol, ph: f64) !void {
    var pmodel = try zchem.protonation.Model.init(allocator);
    defer pmodel.deinit();
    const sites = try pmodel.findSites(allocator, mol, .{
        .min_ph = ph,
        .max_ph = ph,
        .precision = 0.0,
    });
    defer allocator.free(sites);

    var visited = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(visited);
    @memset(visited, false);

    for (sites) |site| {
        const ai: usize = site.atom;
        if (ai >= mol.atoms.items.len or visited[ai]) continue;
        visited[ai] = true;
        const a = &mol.atoms.items[ai];
        const pat = pmodel.patterns[site.pattern];

        if (a.atomic_num == 7 and !pat.neutral_acid) {
            // Basic nitrogen (amine, amidine, guanidine, etc.): protonated -> +1 (+1 H)
            if (site.state == .protonated and a.formal_charge == 0) {
                a.formal_charge = 1;
                a.implicit_hs +|= 1;
            }
        } else if (a.atomic_num == 8 or a.atomic_num == 16 or pat.neutral_acid) {
            // Acidic O/S/N-H (carboxylic acid, sulfonate, phosphate, phenol, sulfonamide): deprotonated -> -1 (-1 H)
            if (site.state == .deprotonated and a.formal_charge == 0 and a.totalHs() > 0) {
                if (a.implicit_hs > 0) {
                    a.implicit_hs -= 1;
                    a.formal_charge = -1;
                } else if (a.explicit_hs > 0) {
                    a.explicit_hs -= 1;
                    a.formal_charge = -1;
                }
            }
        }
    }
}

fn countHydrogens(s: *const sio.Structure) usize {
    var c: usize = 0;
    for (s.atoms) |a| {
        if (a.element == 1) c += 1;
    }
    return c;
}

/// Apply per-residue formal charges from `zhyd`'s `state-json` (`zhyd.protonation.v1`).
/// Assigns each residue's summed formal charge onto its first matching atom so
/// `Structure.sumFormalCharge()` yields the exact charge of any sliced pocket.
pub fn applyZhydStateCharges(allocator: Allocator, s: *sio.Structure, json_bytes: []const u8) !usize {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return 0;
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) return 0;
    const models_val = root.object.get("models") orelse return 0;
    if (models_val != .array or models_val.array.items.len == 0) return 0;
    const model0 = models_val.array.items[0];
    if (model0 != .object) return 0;
    const sites_val = model0.object.get("sites") orelse return 0;
    if (sites_val != .array) return 0;

    var applied: usize = 0;
    for (sites_val.array.items) |site_v| {
        if (site_v != .object) continue;
        const id_v = site_v.object.get("id") orelse continue;
        const st_v = site_v.object.get("state") orelse continue;
        if (id_v != .object or st_v != .object) continue;

        const fc_v = st_v.object.get("formal_charge") orelse continue;
        if (fc_v != .integer) continue;
        const fc: i8 = @intCast(std.math.clamp(fc_v.integer, -120, 120));
        if (fc == 0) continue;

        const comp = if (id_v.object.get("comp_id")) |v| (if (v == .string) v.string else "") else "";
        const ch_auth = if (id_v.object.get("chain_auth")) |v| (if (v == .string) v.string else "") else "";
        const ch_lbl = if (id_v.object.get("chain_label")) |v| (if (v == .string) v.string else "") else "";
        const seq_id: ?i32 = if (id_v.object.get("seq_id")) |v| (if (v == .integer) @intCast(v.integer) else null) else null;
        const auth_seq: ?i32 = if (id_v.object.get("auth_seq_id")) |v| (if (v == .integer) @intCast(v.integer) else null) else null;
        const ins_ch: u8 = blk: {
            if (id_v.object.get("ins_code")) |v| {
                if (v == .string and v.string.len > 0) break :blk v.string[0];
            }
            break :blk ' ';
        };

        for (s.atoms) |*a| {
            if (!std.ascii.eqlIgnoreCase(a.compId(), comp)) continue;
            const ch_match = (ch_auth.len > 0 and std.ascii.eqlIgnoreCase(a.chainId(), ch_auth)) or
                (ch_lbl.len > 0 and std.ascii.eqlIgnoreCase(a.chainId(), ch_lbl));
            if (!ch_match) continue;
            const seq_match = (seq_id != null and a.resseq == seq_id.?) or
                (auth_seq != null and a.resseq == auth_seq.?);
            if (!seq_match) continue;
            if (a.ins_code != ins_ch) continue;
            a.formal_charge = @intCast(std.math.clamp(@as(i32, a.formal_charge) + fc, -120, 120));
            applied += 1;
            break;
        }
    }
    return applied;
}

/// Protonate a protein/complex mmCIF or PDB file via `zhyd`.
pub fn protonateWithZhyd(allocator: Allocator, io: std.Io, input_path: []const u8, opts: Options) !Result {
    const zhyd_bin = try resolveZhydPath(allocator, io, opts.zhyd_path);
    defer allocator.free(zhyd_bin);

    const is_pdb = std.ascii.endsWithIgnoreCase(input_path, ".pdb") or std.ascii.endsWithIgnoreCase(input_path, ".ent");
    const ext = if (is_pdb) "pdb" else "cif";
    const pid = std.c.getpid();
    const out_path = try std.fmt.allocPrint(allocator, "/tmp/zmlip_prot_{d}.{s}", .{ pid, ext });
    defer allocator.free(out_path);
    const state_path = try std.fmt.allocPrint(allocator, "/tmp/zmlip_state_{d}.json", .{pid});
    defer allocator.free(state_path);
    defer std.Io.Dir.deleteFileAbsolute(io, out_path) catch {};
    defer std.Io.Dir.deleteFileAbsolute(io, state_path) catch {};

    const ph_str = try std.fmt.allocPrint(allocator, "{d:.2}", .{opts.ph});
    defer allocator.free(ph_str);

    var argv_list: std.ArrayList([]const u8) = .empty;
    defer argv_list.deinit(allocator);
    try argv_list.appendSlice(allocator, &.{ zhyd_bin, "run", "--ph", ph_str, "--strip-h" });
    if (opts.ligand_sdf) |sdf| {
        try argv_list.appendSlice(allocator, &.{ "--sdf", sdf });
    }
    try argv_list.appendSlice(allocator, &.{ "-o", out_path, "--state-json", state_path, input_path });

    const proc_res = std.process.run(allocator, io, .{
        .argv = argv_list.items,
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    }) catch |err| {
        std.debug.print("zmlip: failed to launch zhyd ('{s}'): {s}\n", .{ zhyd_bin, @errorName(err) });
        return err;
    };
    defer allocator.free(proc_res.stdout);
    defer allocator.free(proc_res.stderr);

    switch (proc_res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("zmlip: zhyd exited with code {d}:\n{s}\n", .{ code, proc_res.stderr });
            return error.ZhydFailed;
        },
        else => {
            std.debug.print("zmlip: zhyd terminated abnormally:\n{s}\n", .{proc_res.stderr});
            return error.ZhydFailed;
        },
    }

    var struc = try sio.readStructureFile(allocator, io, out_path);
    errdefer struc.deinit();

    var n_charged: usize = 0;
    if (std.Io.Dir.cwd().readFileAlloc(io, state_path, allocator, .unlimited)) |state_bytes| {
        defer allocator.free(state_bytes);
        n_charged = try applyZhydStateCharges(allocator, &struc, state_bytes);
    } else |_| {}

    const n_h_clashes = countHydrogenClashes(&struc, 0.3);
    if (n_h_clashes > 0) {
        std.debug.print(
            "zmlip: WARNING: {d} overlapping H-H pair(s) (<0.3 A) detected after zhyd protonation (often caused by multi-alt-conf disordered ligands); inspect/filter input before trusting energies\n",
            .{n_h_clashes},
        );
    }

    return .{
        .structure = struc,
        .n_hydrogens_added = countHydrogens(&struc),
        .n_charged_sites = n_charged,
        .total_formal_charge = struc.sumFormalCharge(),
    };
}

fn countHydrogenClashes(s: *const sio.Structure, cutoff: f32) usize {
    const c2 = cutoff * cutoff;
    var clashes: usize = 0;
    for (s.atoms, 0..) |a, i| {
        if (a.element != 1) continue;
        for (s.atoms[i + 1 ..]) |b| {
            if (b.element != 1) continue;
            const dx = a.pos[0] - b.pos[0];
            const dy = a.pos[1] - b.pos[1];
            const dz = a.pos[2] - b.pos[2];
            if (dx * dx + dy * dy + dz * dz < c2) clashes += 1;
        }
    }
    return clashes;
}

test "parseSdfWithHs adds explicit hydrogens and preserves formal charges" {
    const alloc = std.testing.allocator;
    // Acetate-like SDF fragment (V2000) with explicit -1 formal charge on O
    const acetate_sdf =
        \\acetate
        \\  zmlip
        \\
        \\  4  3  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    1.5200    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.1200    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.1200   -1.1000    0.0000 O   0  5  0  0  0  0  0  0  0  0  0  0
        \\  1  2  1  0  0  0  0
        \\  2  3  2  0  0  0  0
        \\  2  4  1  0  0  0  0
        \\M  CHG  1   4  -1
        \\M  END
        \\$$$$
        \\
    ;
    var s = try parseSdfWithHs(alloc, acetate_sdf, "LIG", "LIG");
    defer s.deinit();
    try std.testing.expectEqual(@as(usize, 7), s.atoms.len); // 4 heavy + 3 H on methyl C
    try std.testing.expectEqual(@as(i32, -1), s.sumFormalCharge());
}
