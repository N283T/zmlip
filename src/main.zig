//! CLI entry point for `zmlip`:
//!   zmlip eval  --input <file> --weights <orb.safetensors> [--charge Q] [--spin S] [--forces] [--cpu|--gpu] [--json]
//!   zmlip relax --input <file> --out <file> --weights <orb.safetensors> [--fmax 0.05] [--max-steps 200] [--freeze-backbone] [--charge Q] [--spin S] [--cpu|--gpu]
//!   zmlip bind  --complex <file> --ligand-chain <chain|resname> --weights <orb.safetensors> [--pocket-radius 8.0] [--relax] [--charge-complex Q] [--charge-pocket Q] [--charge-ligand Q] [--spin-complex S] [--spin-pocket S] [--spin-ligand S] [--out-json result.json] [--cpu|--gpu]

const std = @import("std");
const build_options = @import("build_options");
const zmlip = @import("zmlip");

const ev_to_kcal = zmlip.orb.ev_to_kcal_mol;

fn printUsage() void {
    std.debug.print(
        \\zmlip {s} - Pure-Zig MLIP engine (orb-v3, AIMNet2, Egret-1S / MACE-OFF23-small)
        \\
        \\Usage:
        \\  zmlip eval  --input <mol.xyz|mol.sdf|complex.cif|complex.pdb> --weights <model.safetensors>
        \\              [--charge Q] [--spin S] [--forces] [--confidence] [--protonate] [--ph 7.4] [--zhyd PATH] [--device auto|cuda|metal|cpu] [--cpu|--gpu] [--json]
        \\  zmlip relax --input <in> --out <out.xyz|out.cif> --weights <model.safetensors>
        \\              [--fmax 0.05] [--max-steps 200] [--freeze-backbone] [--charge Q] [--spin S] [--protonate] [--ph 7.4] [--zhyd PATH] [--device auto|cuda|metal|cpu] [--cpu|--gpu] [--verbose]
        \\  zmlip bind  --complex <complex.cif|complex.pdb> [--ligand-chain <chain|resname> | --ligand-sdf <lig.sdf>] --weights <model.safetensors>
        \\              [--pocket-radius 8.0] [--protonate] [--ph 7.4] [--zhyd PATH] [--cap-termini|--no-cap-termini] [--relax] [--fmax 0.05] [--max-steps 200]
        \\              [--charge-complex Q] [--charge-pocket Q] [--charge-ligand|--ligand-charge Q]
        \\              [--spin-complex S] [--spin-pocket S] [--spin-ligand S]
        \\              [--out-json result.json] [--device auto|cuda|metal|cpu] [--cpu|--gpu]
        \\  zmlip md    --input <in> --weights <model.safetensors> [--ensemble nve|nvt] [--dt 0.5] [--steps 200]
        \\              [--temp 300] [--friction 0.01] [--sample-every 1] [--seed 42] [--freeze-backbone]
        \\              [--traj out.xyz] [--charge Q] [--spin S] [--protonate] [--ph 7.4] [--zhyd PATH] [--ligand-sdf lig.sdf] [--pocket-radius R] [--device auto|cuda|metal|cpu] [--cpu|--gpu] [--json]
        \\
    , .{build_options.version});
}

fn nextArg(args: []const []const u8, i: *usize) ![]const u8 {
    if (i.* + 1 >= args.len) return error.MissingArgValue;
    i.* += 1;
    return args[i.*];
}

fn parseDeviceFlag(val: []const u8) !zmlip.orb.Backend {
    if (std.ascii.eqlIgnoreCase(val, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(val, "cuda")) return .cuda;
    if (std.ascii.eqlIgnoreCase(val, "metal")) return .metal;
    if (std.ascii.eqlIgnoreCase(val, "gpu")) return .gpu;
    if (std.ascii.eqlIgnoreCase(val, "cpu")) return .cpu;
    std.debug.print("Invalid --device '{s}' (expected auto, cuda, metal, gpu, or cpu)\n", .{val});
    return error.InvalidFlag;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) {
        printUsage();
        return;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help")) {
        printUsage();
        return;
    }
    if (std.mem.eql(u8, cmd, "--version")) {
        std.debug.print("zmlip {s}\n", .{build_options.version});
        return;
    }

    if (std.mem.eql(u8, cmd, "eval")) {
        try cmdEval(allocator, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "relax")) {
        try cmdRelax(allocator, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "bind")) {
        try cmdBind(allocator, io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "md")) {
        try cmdMd(allocator, io, args[2..]);
    } else {
        std.debug.print("Unknown subcommand: {s}\n", .{cmd});
        printUsage();
        return error.InvalidSubcommand;
    }
}

fn cmdEval(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var input_path: ?[]const u8 = null;
    var weights_path: ?[]const u8 = null;
    var charge_opt: ?f32 = null;
    var spin: f32 = 1.0;
    var show_forces = false;
    var show_conf = false;
    var json_out = false;
    var do_protonate = false;
    var ph: f32 = 7.4;
    var zhyd_path: ?[]const u8 = null;
    var backend: zmlip.orb.Backend = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--input")) {
            input_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--weights")) {
            weights_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--charge")) {
            charge_opt = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--spin")) {
            spin = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--forces")) {
            show_forces = true;
        } else if (std.mem.eql(u8, a, "--confidence")) {
            show_conf = true;
        } else if (std.mem.eql(u8, a, "--protonate")) {
            do_protonate = true;
        } else if (std.mem.eql(u8, a, "--ph")) {
            ph = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--zhyd")) {
            zhyd_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "--device")) {
            backend = try parseDeviceFlag(try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = .gpu;
        } else {
            std.debug.print("Unknown flag for eval: {s}\n", .{a});
            return error.InvalidFlag;
        }
    }

    const inp = input_path orelse return error.MissingInput;
    const wp = weights_path orelse return error.MissingWeights;

    var struc = if (do_protonate) blk: {
        if (std.ascii.endsWithIgnoreCase(inp, ".sdf") or std.ascii.endsWithIgnoreCase(inp, ".mol")) {
            break :blk try zmlip.protonate.loadProtonatedSdfAtPh(allocator, io, inp, "LIG", "A", ph);
        } else if (std.ascii.endsWithIgnoreCase(inp, ".xyz")) {
            std.debug.print("zmlip: --protonate skipped for XYZ input (no bond topology)\n", .{});
            break :blk try zmlip.structure_io.readStructureFile(allocator, io, inp);
        } else {
            const pr = try zmlip.protonate.protonateWithZhyd(allocator, io, inp, .{ .ph = ph, .zhyd_path = zhyd_path });
            if (!json_out) {
                std.debug.print("zhyd: {d} H atoms present, {d} charged sites (net Q={d})\n", .{ pr.n_hydrogens_added, pr.n_charged_sites, pr.total_formal_charge });
            }
            break :blk pr.structure;
        }
    } else try zmlip.structure_io.readStructureFile(allocator, io, inp);
    defer struc.deinit();
    const arr = try struc.toArrays(allocator);
    defer allocator.free(arr.atomic_numbers);
    defer allocator.free(arr.coords);
    defer allocator.free(arr.backbone_mask);

    const charge: f32 = charge_opt orelse @floatFromInt(struc.sumFormalCharge());

    var model = try zmlip.model.Model.load(allocator, wp, backend);
    defer model.deinit();

    var res = try model.eval(arr.atomic_numbers, arr.coords, .{
        .total_charge = charge,
        .spin_multiplicity = spin,
        .compute_forces = show_forces,
        .compute_confidence = show_conf,
    });
    defer res.deinit();

    var out_buf: [4096]u8 = undefined;
    var fw = std.Io.File.stdout().writer(io, &out_buf);
    const w = &fw.interface;

    if (json_out) {
        try w.print(
            "{{\"model_type\":\"{s}\",\"backend\":\"{s}\",\"n_atoms\":{d},\"n_edges\":{d},\"charge\":{d:.3},\"spin\":{d:.3},\"energy_ev\":{d:.8},\"interaction_energy_ev\":{d:.8},\"reference_energy_ev\":{d:.8},\"zbl_energy_ev\":{d:.8},\"elapsed_ms\":{d:.3}",
            .{ model.modelTypeLabel(), model.backendName(), arr.atomic_numbers.len, res.n_edges, charge, spin, res.energy_ev, res.interaction_energy_ev, res.reference_energy_ev, res.zbl_energy_ev, res.elapsed_ms },
        );
        if (show_forces) {
            try w.print(",\"fmax_ev_a\":{d:.8},\"forces\":[", .{res.fmax()});
            for (0..arr.atomic_numbers.len) |idx| {
                if (idx > 0) try w.writeByte(',');
                try w.print("[{d:.8},{d:.8},{d:.8}]", .{
                    res.forces[idx * 3 + 0],
                    res.forces[idx * 3 + 1],
                    res.forces[idx * 3 + 2],
                });
            }
            try w.writeByte(']');
        }
        try w.writeAll("}\n");
        try w.flush();
        return;
    }

    try w.print("Model:   {s}  Backend: {s}\n", .{ model.modelTypeLabel(), model.backendName() });
    try w.print("Input:   {s} ({d} atoms, {d} edges, Q={d:.1}, S={d:.1})\n", .{ inp, arr.atomic_numbers.len, res.n_edges, charge, spin });
    try w.print("Energy:  {d:.6} eV ({d:.3} kcal/mol)\n", .{ res.energy_ev, res.energy_ev * ev_to_kcal });
    try w.print("  int:   {d:.6} eV  |  ref: {d:.6} eV  |  zbl: {d:.6} eV\n", .{ res.interaction_energy_ev, res.reference_energy_ev, res.zbl_energy_ev });
    try w.print("Time:    {d:.2} ms\n", .{res.elapsed_ms});
    if (show_forces) {
        try w.print("fmax:    {d:.6} eV/A\n", .{res.fmax()});
        const show_n = @min(arr.atomic_numbers.len, @as(usize, 20));
        for (0..show_n) |idx| {
            try w.print("  atom {d:4} (Z={d:2}): [{d:10.6}, {d:10.6}, {d:10.6}] eV/A\n", .{
                idx,
                arr.atomic_numbers[idx],
                res.forces[idx * 3 + 0],
                res.forces[idx * 3 + 1],
                res.forces[idx * 3 + 2],
            });
        }
        if (arr.atomic_numbers.len > show_n) {
            try w.print("  ... ({d} more atoms; use --json for full force array)\n", .{arr.atomic_numbers.len - show_n});
        }
    }
    try w.flush();
}

fn cmdRelax(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_path: ?[]const u8 = null;
    var fmax: f32 = 0.05;
    var max_steps: usize = 200;
    var freeze_backbone = false;
    var charge_opt: ?f32 = null;
    var spin: f32 = 1.0;
    var verbose = false;
    var do_protonate = false;
    var ph: f32 = 7.4;
    var zhyd_path: ?[]const u8 = null;
    var backend: zmlip.orb.Backend = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--input")) {
            input_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--out")) {
            out_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--weights")) {
            weights_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--fmax")) {
            fmax = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--max-steps")) {
            max_steps = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--freeze-backbone")) {
            freeze_backbone = true;
        } else if (std.mem.eql(u8, a, "--charge")) {
            charge_opt = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--spin")) {
            spin = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--protonate")) {
            do_protonate = true;
        } else if (std.mem.eql(u8, a, "--ph")) {
            ph = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--zhyd")) {
            zhyd_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--verbose")) {
            verbose = true;
        } else if (std.mem.eql(u8, a, "--device")) {
            backend = try parseDeviceFlag(try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = .gpu;
        } else {
            std.debug.print("Unknown flag for relax: {s}\n", .{a});
            return error.InvalidFlag;
        }
    }

    const inp = input_path orelse return error.MissingInput;
    const outp = out_path orelse return error.MissingOut;
    const wp = weights_path orelse return error.MissingWeights;

    var struc = if (do_protonate) blk: {
        if (std.ascii.endsWithIgnoreCase(inp, ".sdf") or std.ascii.endsWithIgnoreCase(inp, ".mol")) {
            break :blk try zmlip.protonate.loadProtonatedSdfAtPh(allocator, io, inp, "LIG", "A", ph);
        } else if (std.ascii.endsWithIgnoreCase(inp, ".xyz")) {
            std.debug.print("zmlip: --protonate skipped for XYZ input (no bond topology)\n", .{});
            break :blk try zmlip.structure_io.readStructureFile(allocator, io, inp);
        } else {
            const pr = try zmlip.protonate.protonateWithZhyd(allocator, io, inp, .{ .ph = ph, .zhyd_path = zhyd_path });
            std.debug.print("zhyd: {d} H atoms present, {d} charged sites (net Q={d})\n", .{ pr.n_hydrogens_added, pr.n_charged_sites, pr.total_formal_charge });
            break :blk pr.structure;
        }
    } else try zmlip.structure_io.readStructureFile(allocator, io, inp);
    defer struc.deinit();
    const arr = try struc.toArrays(allocator);
    defer allocator.free(arr.atomic_numbers);
    defer allocator.free(arr.coords);
    defer allocator.free(arr.backbone_mask);
    const charge: f32 = charge_opt orelse @floatFromInt(struc.sumFormalCharge());

    var model = try zmlip.model.Model.load(allocator, wp, backend);
    defer model.deinit();

    var opt = try zmlip.lbfgs.relax(allocator, &model, arr.atomic_numbers, arr.coords, .{
        .fmax = fmax,
        .max_steps = max_steps,
        .total_charge = charge,
        .spin_multiplicity = spin,
        .fixed_mask = if (freeze_backbone) arr.backbone_mask else null,
        .verbose = verbose,
    });
    defer opt.deinit();

    var comment_buf: [256]u8 = undefined;
    const comment = try std.fmt.bufPrint(&comment_buf, "zmlip relaxed E={d:.6} eV fmax={d:.4} eV/A steps={d}", .{
        opt.final_energy_ev, opt.final_fmax, opt.steps,
    });
    if (std.ascii.endsWithIgnoreCase(outp, ".cif") or std.ascii.endsWithIgnoreCase(outp, ".mmcif")) {
        struc.updateCoords(opt.coords);
        try zmlip.structure_io.writeCifFile(allocator, io, outp, &struc);
    } else {
        try zmlip.structure_io.writeXyzFile(allocator, io, outp, arr.atomic_numbers, opt.coords, comment);
    }

    std.debug.print(
        "Relaxed {s} -> {s} ({s}, {d} steps, converged={any})\n  E: {d:.6} -> {d:.6} eV (dE={d:.3} kcal/mol)\n  fmax: {d:.4} -> {d:.4} eV/A\n",
        .{
            inp,
            outp,
            model.backendName(),
            opt.steps,
            opt.converged,
            opt.initial_energy_ev,
            opt.final_energy_ev,
            (opt.final_energy_ev - opt.initial_energy_ev) * ev_to_kcal,
            opt.initial_fmax,
            opt.final_fmax,
        },
    );
}

fn cmdBind(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var complex_path: ?[]const u8 = null;
    var ligand_sel: ?[]const u8 = null;
    var ligand_sdf: ?[]const u8 = null;
    var weights_path: ?[]const u8 = null;
    var pocket_radius: f32 = 8.0;
    var do_protonate = false;
    var ph: f32 = 7.4;
    var zhyd_path: ?[]const u8 = null;
    var cap_termini_opt: ?bool = null;
    var do_relax = false;
    var fmax: f32 = 0.05;
    var max_steps: usize = 200;
    var q_complex: ?f32 = null;
    var q_pocket: ?f32 = null;
    var q_ligand: ?f32 = null;
    var s_complex: f32 = 1.0;
    var s_pocket: f32 = 1.0;
    var s_ligand: f32 = 1.0;
    var out_json: ?[]const u8 = null;
    var backend: zmlip.orb.Backend = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--complex")) {
            complex_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-chain")) {
            ligand_sel = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-sdf")) {
            ligand_sdf = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--weights")) {
            weights_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--pocket-radius")) {
            pocket_radius = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--protonate")) {
            do_protonate = true;
        } else if (std.mem.eql(u8, a, "--ph")) {
            ph = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--zhyd")) {
            zhyd_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--cap-termini")) {
            cap_termini_opt = true;
        } else if (std.mem.eql(u8, a, "--no-cap-termini")) {
            cap_termini_opt = false;
        } else if (std.mem.eql(u8, a, "--relax")) {
            do_relax = true;
        } else if (std.mem.eql(u8, a, "--fmax")) {
            fmax = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--max-steps")) {
            max_steps = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--charge-complex")) {
            q_complex = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--charge-pocket")) {
            q_pocket = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--charge-ligand") or std.mem.eql(u8, a, "--ligand-charge")) {
            q_ligand = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--spin-complex")) {
            s_complex = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--spin-pocket")) {
            s_pocket = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--spin-ligand")) {
            s_ligand = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--out-json")) {
            out_json = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--device")) {
            backend = try parseDeviceFlag(try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = .gpu;
        } else {
            std.debug.print("Unknown flag for bind: {s}\n", .{a});
            return error.InvalidFlag;
        }
    }

    const cp = complex_path orelse return error.MissingComplex;
    const lsel = ligand_sel orelse (if (ligand_sdf != null) "ZLG" else return error.MissingLigandChain);
    const wp = weights_path orelse return error.MissingWeights;

    var rec_or_full = if (do_protonate) blk: {
        const pr = try zmlip.protonate.protonateWithZhyd(allocator, io, cp, .{
            .ph = ph,
            .zhyd_path = zhyd_path,
            .ligand_sdf = null, // SDF ligand is protonated via zchem below when --ligand-sdf is set
        });
        std.debug.print("zhyd: protonated receptor ({d} H atoms, {d} charged sites, net Q={d})\n", .{
            pr.n_hydrogens_added, pr.n_charged_sites, pr.total_formal_charge,
        });
        break :blk pr.structure;
    } else try zmlip.structure_io.readStructureFile(allocator, io, cp);
    defer rec_or_full.deinit();

    var merged_opt: ?zmlip.structure_io.Structure = null;
    defer if (merged_opt) |*m| m.deinit();
    var lig_s_opt: ?zmlip.structure_io.Structure = if (ligand_sdf) |sdf_path| blk: {
        const ls = if (do_protonate)
            try zmlip.protonate.loadProtonatedSdfAtPh(allocator, io, sdf_path, lsel, lsel, ph)
        else blk2: {
            const s = try zmlip.structure_io.readStructureFile(allocator, io, sdf_path);
            for (s.atoms) |*a| {
                a.* = zmlip.structure_io.makeAtomPublic(true, a.element, a.formal_charge, a.atomName(), lsel, lsel, 1, ' ', a.pos);
            }
            break :blk2 s;
        };
        break :blk ls;
    } else null;
    defer if (lig_s_opt) |*ls| ls.deinit();

    const full_ptr: *const zmlip.structure_io.Structure = if (lig_s_opt) |*ls| blk: {
        merged_opt = try zmlip.structure_io.mergeStructures(allocator, &rec_or_full, ls);
        break :blk &merged_opt.?;
    } else &rec_or_full;

    const cap_termini = cap_termini_opt orelse do_protonate;
    var split = try zmlip.structure_io.extractPocketOpts(allocator, full_ptr, lsel, pocket_radius, cap_termini);
    defer split.deinit();

    const c_arr = try split.complex.toArrays(allocator);
    defer allocator.free(c_arr.atomic_numbers);
    defer allocator.free(c_arr.coords);
    defer allocator.free(c_arr.backbone_mask);
    const p_arr = try split.pocket.toArrays(allocator);
    defer allocator.free(p_arr.atomic_numbers);
    defer allocator.free(p_arr.coords);
    defer allocator.free(p_arr.backbone_mask);
    const l_arr = try split.ligand.toArrays(allocator);
    defer allocator.free(l_arr.atomic_numbers);
    defer allocator.free(l_arr.coords);
    defer allocator.free(l_arr.backbone_mask);

    const qc: f32 = q_complex orelse @floatFromInt(split.complex.sumFormalCharge());
    const qp: f32 = q_pocket orelse @floatFromInt(split.pocket.sumFormalCharge());
    const ql: f32 = q_ligand orelse @floatFromInt(split.ligand.sumFormalCharge());
    if (!do_protonate) {
        var nh: usize = 0;
        for (c_arr.atomic_numbers) |z| {
            if (z == 1) nh += 1;
        }
        if (nh == 0) {
            std.debug.print("zmlip: hint: complex pocket has 0 hydrogens; pass --protonate for physically valid MLIP energies\n", .{});
        }
    }

    var model = try zmlip.model.Model.load(allocator, wp, backend);
    defer model.deinit();

    const complex_coords = try allocator.dupe(f32, c_arr.coords);
    defer allocator.free(complex_coords);
    const lig_bound_coords = try allocator.dupe(f32, l_arr.coords);
    defer allocator.free(lig_bound_coords);

    var e_complex: f64 = 0.0;
    var e_pocket: f64 = 0.0;
    var e_lig_bound: f64 = 0.0;
    var e_lig_free: f64 = 0.0;

    if (do_relax) {
        // Freeze receptor backbone during complex relaxation
        const fixed = try allocator.alloc(bool, c_arr.atomic_numbers.len);
        defer allocator.free(fixed);
        for (0..fixed.len) |idx| fixed[idx] = !split.is_ligand[idx] and c_arr.backbone_mask[idx];
        var rc = try zmlip.lbfgs.relax(allocator, &model, c_arr.atomic_numbers, c_arr.coords, .{
            .fmax = fmax,
            .max_steps = max_steps,
            .total_charge = qc,
            .spin_multiplicity = s_complex,
            .fixed_mask = fixed,
        });
        defer rc.deinit();
        @memcpy(complex_coords, rc.coords);
        e_complex = rc.final_energy_ev;

        // Extract relaxed pocket and bound ligand poses from relaxed complex
        var pi: usize = 0;
        var li: usize = 0;
        for (0..split.is_ligand.len) |idx| {
            if (split.is_ligand[idx]) {
                lig_bound_coords[li * 3 + 0] = complex_coords[idx * 3 + 0];
                lig_bound_coords[li * 3 + 1] = complex_coords[idx * 3 + 1];
                lig_bound_coords[li * 3 + 2] = complex_coords[idx * 3 + 2];
                li += 1;
            } else {
                p_arr.coords[pi * 3 + 0] = complex_coords[idx * 3 + 0];
                p_arr.coords[pi * 3 + 1] = complex_coords[idx * 3 + 1];
                p_arr.coords[pi * 3 + 2] = complex_coords[idx * 3 + 2];
                pi += 1;
            }
        }

        var rl = try zmlip.lbfgs.relax(allocator, &model, l_arr.atomic_numbers, lig_bound_coords, .{
            .fmax = fmax,
            .max_steps = max_steps,
            .total_charge = ql,
            .spin_multiplicity = s_ligand,
        });
        defer rl.deinit();
        e_lig_free = rl.final_energy_ev;

        var ep_res = try model.eval(p_arr.atomic_numbers, p_arr.coords, .{ .total_charge = qp, .spin_multiplicity = s_pocket, .compute_forces = false });
        defer ep_res.deinit();
        e_pocket = ep_res.energy_ev;
        var elb_res = try model.eval(l_arr.atomic_numbers, lig_bound_coords, .{ .total_charge = ql, .spin_multiplicity = s_ligand, .compute_forces = false });
        defer elb_res.deinit();
        e_lig_bound = elb_res.energy_ev;
    } else {
        var ec = try model.eval(c_arr.atomic_numbers, complex_coords, .{ .total_charge = qc, .spin_multiplicity = s_complex, .compute_forces = false });
        defer ec.deinit();
        e_complex = ec.energy_ev;
        var ep = try model.eval(p_arr.atomic_numbers, p_arr.coords, .{ .total_charge = qp, .spin_multiplicity = s_pocket, .compute_forces = false });
        defer ep.deinit();
        e_pocket = ep.energy_ev;
        var elb = try model.eval(l_arr.atomic_numbers, lig_bound_coords, .{ .total_charge = ql, .spin_multiplicity = s_ligand, .compute_forces = false });
        defer elb.deinit();
        e_lig_bound = elb.energy_ev;
        e_lig_free = e_lig_bound; // Without --relax, free == bound pose (strain = 0)
    }

    const de_int_ev = e_complex - e_pocket - e_lig_bound;
    const de_strain_ev = e_lig_bound - e_lig_free;
    const de_bind_ev = e_complex - e_pocket - e_lig_free;

    // Empirical Eisenberg-McLachlan SASA solvation term via zchem.sasa
    const sasa_c = try zmlip.structure_io.computeSasaSolvationKcal(allocator, c_arr.atomic_numbers, complex_coords);
    const sasa_p = try zmlip.structure_io.computeSasaSolvationKcal(allocator, p_arr.atomic_numbers, p_arr.coords);
    const sasa_l = try zmlip.structure_io.computeSasaSolvationKcal(allocator, l_arr.atomic_numbers, lig_bound_coords);
    const dg_solv_kcal = sasa_c.g_solv_kcal - sasa_p.g_solv_kcal - sasa_l.g_solv_kcal;
    const d_sasa = sasa_c.total_sasa - sasa_p.total_sasa - sasa_l.total_sasa;
    const dg_est_kcal = de_bind_ev * ev_to_kcal + dg_solv_kcal;

    var out_buf: [4096]u8 = undefined;
    var fw = std.Io.File.stdout().writer(io, &out_buf);
    const w = &fw.interface;

    try w.print("zmlip bind | model: {s} | backend: {s}\n", .{ model.modelTypeLabel(), model.backendName() });
    try w.print("Complex: {s} | Ligand selector: {s} | Pocket radius: {d:.1} A | Protonated: {any} | Relax: {any}\n", .{ cp, lsel, pocket_radius, do_protonate, do_relax });
    try w.print("Atoms:   complex={d}  pocket={d}  ligand={d}  caps={d}  |  Q=(c:{d:.0}, p:{d:.0}, l:{d:.0})  |  dSASA={d:.2} A^2\n", .{
        c_arr.atomic_numbers.len, p_arr.atomic_numbers.len, l_arr.atomic_numbers.len, split.n_caps_added, qc, qp, ql, d_sasa,
    });
    try w.writeAll("\nComponent            |           eV |     kcal/mol\n");
    try w.writeAll("---------------------+--------------+-------------\n");
    try w.print("E_complex            | {d:12.4} | {d:12.2}\n", .{ e_complex, e_complex * ev_to_kcal });
    try w.print("E_pocket             | {d:12.4} | {d:12.2}\n", .{ e_pocket, e_pocket * ev_to_kcal });
    try w.print("E_ligand_bound       | {d:12.4} | {d:12.2}\n", .{ e_lig_bound, e_lig_bound * ev_to_kcal });
    try w.print("E_ligand_free        | {d:12.4} | {d:12.2}\n", .{ e_lig_free, e_lig_free * ev_to_kcal });
    try w.writeAll("---------------------+--------------+-------------\n");
    try w.print("dE_int               | {d:12.4} | {d:12.2}\n", .{ de_int_ev, de_int_ev * ev_to_kcal });
    try w.print("dE_strain            | {d:12.4} | {d:12.2}\n", .{ de_strain_ev, de_strain_ev * ev_to_kcal });
    try w.print("dE_bind (gas-phase)  | {d:12.4} | {d:12.2}\n", .{ de_bind_ev, de_bind_ev * ev_to_kcal });
    try w.print("dG_solv (SASA EM)    | {d:12.4} | {d:12.2}\n", .{ dg_solv_kcal / ev_to_kcal, dg_solv_kcal });
    try w.print("dG_est (ML-GBSA)     | {d:12.4} | {d:12.2}\n", .{ dg_est_kcal / ev_to_kcal, dg_est_kcal });
    try w.writeAll(
        \\
        \\CAVEAT: dE_bind is a gas-phase potential energy difference. dG_est (ML-GBSA) is a
        \\single-structure approximation using Eisenberg-McLachlan SASA solvation that omits
        \\conformational/vibrational entropy (-TdS), explicit solvent/bridging waters, and
        \\protonation/tautomer equilibria. It is NOT a substitute for rigorous FEP/TI free energies.
        \\
    );
    try w.flush();

    if (out_json) |jp| {
        const json = try std.fmt.allocPrint(allocator,
            \\{{
            \\  "model_type": "{s}",
            \\  "backend": "{s}",
            \\  "complex": "{s}",
            \\  "ligand_selector": "{s}",
            \\  "pocket_radius_angstrom": {d:.2},
            \\  "protonated": {any},
            \\  "ph": {d:.2},
            \\  "relaxed": {any},
            \\  "q_complex": {d:.2},
            \\  "q_pocket": {d:.2},
            \\  "q_ligand": {d:.2},
            \\  "n_atoms_complex": {d},
            \\  "n_atoms_pocket": {d},
            \\  "n_atoms_ligand": {d},
            \\  "n_terminal_caps": {d},
            \\  "delta_sasa_angstrom2": {d:.4},
            \\  "e_complex_ev": {d:.8},
            \\  "e_pocket_ev": {d:.8},
            \\  "e_ligand_bound_ev": {d:.8},
            \\  "e_ligand_free_ev": {d:.8},
            \\  "de_int_ev": {d:.8},
            \\  "de_strain_ev": {d:.8},
            \\  "de_bind_ev": {d:.8},
            \\  "de_int_kcal_mol": {d:.4},
            \\  "de_strain_kcal_mol": {d:.4},
            \\  "de_bind_kcal_mol": {d:.4},
            \\  "dg_solv_sasa_kcal_mol": {d:.4},
            \\  "dg_est_ml_gbsa_kcal_mol": {d:.4}
            \\}}
            \\
        , .{
            model.modelTypeLabel(),
            model.backendName(),
            cp,
            lsel,
            pocket_radius,
            do_protonate,
            ph,
            do_relax,
            qc,
            qp,
            ql,
            c_arr.atomic_numbers.len,
            p_arr.atomic_numbers.len,
            l_arr.atomic_numbers.len,
            split.n_caps_added,
            d_sasa,
            e_complex,
            e_pocket,
            e_lig_bound,
            e_lig_free,
            de_int_ev,
            de_strain_ev,
            de_bind_ev,
            de_int_ev * ev_to_kcal,
            de_strain_ev * ev_to_kcal,
            de_bind_ev * ev_to_kcal,
            dg_solv_kcal,
            dg_est_kcal,
        });
        defer allocator.free(json);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = jp, .data = json });
    }
}

fn cmdMd(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var input_path: ?[]const u8 = null;
    var ligand_sdf: ?[]const u8 = null;
    var ligand_sel: []const u8 = "ZLG";
    var pocket_radius: ?f32 = null;
    var weights_path: ?[]const u8 = null;
    var ensemble: zmlip.md.Ensemble = .nvt;
    var dt_fs: f64 = 0.5;
    var steps: usize = 200;
    var temp_k: f64 = 300.0;
    var friction: f64 = 0.01;
    var sample_every: usize = 1;
    var seed: u64 = 42;
    var freeze_backbone = false;
    var traj_path: ?[]const u8 = null;
    var charge_opt: ?f32 = null;
    var spin: f32 = 1.0;
    var do_protonate = false;
    var ph: f32 = 7.4;
    var zhyd_path: ?[]const u8 = null;
    var json_out = false;
    var backend: zmlip.orb.Backend = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--input") or std.mem.eql(u8, a, "--complex")) {
            input_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-sdf")) {
            ligand_sdf = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-chain")) {
            ligand_sel = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--pocket-radius")) {
            pocket_radius = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--weights")) {
            weights_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--ensemble")) {
            const es = try nextArg(args, &i);
            if (std.ascii.eqlIgnoreCase(es, "nve")) {
                ensemble = .nve;
            } else if (std.ascii.eqlIgnoreCase(es, "nvt")) {
                ensemble = .nvt;
            } else {
                std.debug.print("Invalid --ensemble '{s}' (expected nve or nvt)\n", .{es});
                return error.InvalidFlag;
            }
        } else if (std.mem.eql(u8, a, "--dt")) {
            dt_fs = try std.fmt.parseFloat(f64, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--steps")) {
            steps = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--temp")) {
            temp_k = try std.fmt.parseFloat(f64, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--friction")) {
            friction = try std.fmt.parseFloat(f64, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--sample-every")) {
            sample_every = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--seed")) {
            seed = try std.fmt.parseInt(u64, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--freeze-backbone")) {
            freeze_backbone = true;
        } else if (std.mem.eql(u8, a, "--traj")) {
            traj_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--charge")) {
            charge_opt = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--spin")) {
            spin = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--protonate")) {
            do_protonate = true;
        } else if (std.mem.eql(u8, a, "--ph")) {
            ph = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--zhyd")) {
            zhyd_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "--device")) {
            backend = try parseDeviceFlag(try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = .gpu;
        } else {
            std.debug.print("Unknown flag for md: {s}\n", .{a});
            return error.InvalidFlag;
        }
    }

    const inp = input_path orelse return error.MissingInput;
    const wp = weights_path orelse return error.MissingWeights;

    var base_struc = if (do_protonate) blk: {
        if (std.ascii.endsWithIgnoreCase(inp, ".sdf") or std.ascii.endsWithIgnoreCase(inp, ".mol")) {
            break :blk try zmlip.protonate.loadProtonatedSdfAtPh(allocator, io, inp, "LIG", "A", ph);
        } else if (std.ascii.endsWithIgnoreCase(inp, ".xyz")) {
            std.debug.print("zmlip: --protonate skipped for XYZ input (no bond topology)\n", .{});
            break :blk try zmlip.structure_io.readStructureFile(allocator, io, inp);
        } else {
            const pr = try zmlip.protonate.protonateWithZhyd(allocator, io, inp, .{ .ph = ph, .zhyd_path = zhyd_path });
            break :blk pr.structure;
        }
    } else try zmlip.structure_io.readStructureFile(allocator, io, inp);
    defer base_struc.deinit();

    var lig_opt: ?zmlip.structure_io.Structure = if (ligand_sdf) |sdf_path| blk: {
        const ls = if (do_protonate)
            try zmlip.protonate.loadProtonatedSdfAtPh(allocator, io, sdf_path, ligand_sel, ligand_sel, ph)
        else blk2: {
            const s = try zmlip.structure_io.readStructureFile(allocator, io, sdf_path);
            for (s.atoms) |*a| {
                a.* = zmlip.structure_io.makeAtomPublic(true, a.element, a.formal_charge, a.atomName(), ligand_sel, ligand_sel, 1, ' ', a.pos);
            }
            break :blk2 s;
        };
        break :blk ls;
    } else null;
    defer if (lig_opt) |*ls| ls.deinit();

    var merged_opt: ?zmlip.structure_io.Structure = null;
    defer if (merged_opt) |*m| m.deinit();
    const full_ptr: *const zmlip.structure_io.Structure = if (lig_opt) |*ls| blk: {
        merged_opt = try zmlip.structure_io.mergeStructures(allocator, &base_struc, ls);
        break :blk &merged_opt.?;
    } else &base_struc;

    var split_opt: ?zmlip.structure_io.PocketSplit = if (pocket_radius) |rad|
        try zmlip.structure_io.extractPocketOpts(allocator, full_ptr, ligand_sel, rad, do_protonate)
    else
        null;
    defer if (split_opt) |*sp| sp.deinit();

    const active: *const zmlip.structure_io.Structure = if (split_opt) |*sp| &sp.complex else full_ptr;
    const arr = try active.toArrays(allocator);
    defer allocator.free(arr.atomic_numbers);
    defer allocator.free(arr.coords);
    defer allocator.free(arr.backbone_mask);
    const charge: f32 = charge_opt orelse @floatFromInt(active.sumFormalCharge());

    var model = try zmlip.model.Model.load(allocator, wp, backend);
    defer model.deinit();

    var res = try zmlip.md.run(allocator, io, &model, arr.atomic_numbers, arr.coords, .{
        .ensemble = ensemble,
        .dt_fs = dt_fs,
        .steps = steps,
        .temp_k = temp_k,
        .friction_inv_fs = friction,
        .sample_every = sample_every,
        .seed = seed,
        .total_charge = charge,
        .spin_multiplicity = spin,
        .fixed_mask = if (freeze_backbone) arr.backbone_mask else null,
    }, traj_path);
    defer res.deinit();

    var out_buf: [4096]u8 = undefined;
    var fw = std.Io.File.stdout().writer(io, &out_buf);
    const w = &fw.interface;
    if (json_out) {
        try w.print(
            "{{\"model_type\":\"{s}\",\"backend\":\"{s}\",\"ensemble\":\"{s}\",\"n_atoms\":{d},\"charge\":{d:.2},\"steps\":{d},\"dt_fs\":{d:.3},\"total_time_fs\":{d:.2},\"initial_e_tot_ev\":{d:.8},\"final_e_tot_ev\":{d:.8},\"max_abs_drift_ev_per_atom\":{d:.8},\"mean_temp_k\":{d:.3},\"elapsed_ms\":{d:.3},\"frames\":{d}}}\n",
            .{
                model.modelTypeLabel(),
                model.backendName(),
                @tagName(ensemble),
                arr.atomic_numbers.len,
                charge,
                steps,
                dt_fs,
                @as(f64, @floatFromInt(steps)) * dt_fs,
                res.initial_e_tot_ev,
                res.final_e_tot_ev,
                res.max_abs_drift_ev_per_atom,
                res.mean_temp_k,
                res.elapsed_ms,
                res.stats.len,
            },
        );
        try w.flush();
        return;
    }

    try w.print("zmlip md | model: {s} | backend: {s} | ensemble: {s}\n", .{ model.modelTypeLabel(), model.backendName(), @tagName(ensemble) });
    try w.print("Atoms:   {d}  |  Q={d:.1}  |  steps={d}  dt={d:.3} fs  ({d:.1} fs total)  |  time={d:.1} ms ({d:.2} ms/step)\n", .{
        arr.atomic_numbers.len,
        charge,
        steps,
        dt_fs,
        @as(f64, @floatFromInt(steps)) * dt_fs,
        res.elapsed_ms,
        res.elapsed_ms / @as(f64, @floatFromInt(@max(steps, 1))),
    });
    try w.print("E_tot:   {d:.6} -> {d:.6} eV  |  max |dE|/atom = {e:.3} eV/atom  |  <T> = {d:.2} K\n", .{
        res.initial_e_tot_ev,
        res.final_e_tot_ev,
        res.max_abs_drift_ev_per_atom,
        res.mean_temp_k,
    });
    if (traj_path) |tp| try w.print("Traj:    {s} ({d} frames)\n", .{ tp, res.stats.len });
    try w.flush();
}
