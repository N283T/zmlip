//! Pure-Zig structure I/O for `zmlip`: XYZ, SDF/MOL, PDB, and mmCIF readers,
//! XYZ & mmCIF writers, ligand/pocket slicing for binding energy decomposition,
//! and Eisenberg-McLachlan SASA implicit solvation via `zchem.sasa`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");

pub const Atom = struct {
    is_het: bool,
    element: u8,
    formal_charge: i8 = 0,
    atom_name: [4]u8 = .{ ' ', ' ', ' ', ' ' },
    atom_name_len: u8 = 0,
    comp_id: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' },
    comp_id_len: u8 = 0,
    chain_id: [4]u8 = .{ 'A', ' ', ' ', ' ' },
    chain_id_len: u8 = 1,
    resseq: i32 = 1,
    ins_code: u8 = ' ',
    pos: [3]f32,

    pub fn atomName(self: *const Atom) []const u8 {
        return self.atom_name[0..self.atom_name_len];
    }

    pub fn compId(self: *const Atom) []const u8 {
        return self.comp_id[0..self.comp_id_len];
    }

    pub fn chainId(self: *const Atom) []const u8 {
        return self.chain_id[0..self.chain_id_len];
    }

    pub fn isBackbone(self: *const Atom) bool {
        if (self.is_het) return false;
        const n = self.atomName();
        return std.mem.eql(u8, n, "N") or
            std.mem.eql(u8, n, "CA") or
            std.mem.eql(u8, n, "C") or
            std.mem.eql(u8, n, "O") or
            std.mem.eql(u8, n, "OXT");
    }
};

pub const Structure = struct {
    allocator: Allocator,
    atoms: []Atom,

    pub fn deinit(self: *Structure) void {
        self.allocator.free(self.atoms);
        self.* = undefined;
    }

    pub fn toArrays(self: *const Structure, allocator: Allocator) !struct {
        atomic_numbers: []u8,
        coords: []f32,
        backbone_mask: []bool,
    } {
        const n = self.atoms.len;
        const zs = try allocator.alloc(u8, n);
        errdefer allocator.free(zs);
        const cs = try allocator.alloc(f32, n * 3);
        errdefer allocator.free(cs);
        const bm = try allocator.alloc(bool, n);
        errdefer allocator.free(bm);
        for (self.atoms, 0..) |a, i| {
            zs[i] = a.element;
            cs[i * 3 + 0] = a.pos[0];
            cs[i * 3 + 1] = a.pos[1];
            cs[i * 3 + 2] = a.pos[2];
            bm[i] = a.isBackbone();
        }
        return .{ .atomic_numbers = zs, .coords = cs, .backbone_mask = bm };
    }

    pub fn sumFormalCharge(self: *const Structure) i32 {
        var total: i32 = 0;
        for (self.atoms) |a| total += a.formal_charge;
        return total;
    }

    pub fn updateCoords(self: *Structure, coords: []const f32) void {
        for (self.atoms, 0..) |*a, i| {
            a.pos = .{ coords[i * 3 + 0], coords[i * 3 + 1], coords[i * 3 + 2] };
        }
    }
};

fn isWater(comp: []const u8) bool {
    return std.ascii.eqlIgnoreCase(comp, "HOH") or
        std.ascii.eqlIgnoreCase(comp, "WAT") or
        std.ascii.eqlIgnoreCase(comp, "DOD") or
        std.ascii.eqlIgnoreCase(comp, "SOL");
}

fn parseElement(sym_raw: []const u8, atom_name: []const u8) u8 {
    const sym = std.mem.trim(u8, sym_raw, " \t\r\n");
    if (sym.len > 0 and sym[0] != '.' and sym[0] != '?') {
        var buf: [2]u8 = undefined;
        const n = @min(sym.len, 2);
        buf[0] = std.ascii.toUpper(sym[0]);
        if (n == 2) buf[1] = std.ascii.toLower(sym[1]);
        if (zchem.element.fromSymbol(buf[0..n])) |z| {
            if (z > 0) return z;
        }
    }
    var buf: [2]u8 = undefined;
    var blen: usize = 0;
    for (atom_name) |ch| {
        if (std.ascii.isAlphabetic(ch)) {
            buf[blen] = ch;
            blen += 1;
            if (blen == 2) break;
        }
    }
    if (blen >= 2) {
        const two_elems = [_][]const u8{ "CL", "FE", "BR", "SE", "ZN", "MG", "MN", "CU", "CO", "NI", "NA", "LI", "SI", "AS", "CA", "CD", "HG", "PB", "PT", "AU", "AG", "SN" };
        for (two_elems) |te| {
            if (std.ascii.eqlIgnoreCase(buf[0..2], te)) {
                var norm = [2]u8{ std.ascii.toUpper(buf[0]), std.ascii.toLower(buf[1]) };
                if (zchem.element.fromSymbol(&norm)) |z| {
                    if (z > 0) return z;
                }
            }
        }
    }
    if (blen >= 1) {
        var one = [1]u8{std.ascii.toUpper(buf[0])};
        if (zchem.element.fromSymbol(&one)) |z| {
            if (z > 0) return z;
        }
    }
    return 6;
}

fn isPolymerComp(comp: []const u8) bool {
    const aa3 = [_][]const u8{
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "MSE", "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "SEP",
        "TPO", "PTR", "DA",  "DC",  "DG",  "DT",  "A",   "C",   "G",   "U",
    };
    for (aa3) |k| {
        if (std.ascii.eqlIgnoreCase(comp, k)) return true;
    }
    return false;
}

pub fn makeAtomPublic(
    is_het: bool,
    element: u8,
    formal_charge: i8,
    atom_name: []const u8,
    comp_id: []const u8,
    chain_id: []const u8,
    resseq: i32,
    ins_code: u8,
    pos: [3]f32,
) Atom {
    return makeAtom(is_het, element, formal_charge, atom_name, comp_id, chain_id, resseq, ins_code, pos);
}

pub fn mergeStructures(allocator: Allocator, a: *const Structure, b: *const Structure) !Structure {
    const out = try allocator.alloc(Atom, a.atoms.len + b.atoms.len);
    @memcpy(out[0..a.atoms.len], a.atoms);
    @memcpy(out[a.atoms.len..], b.atoms);
    return .{ .allocator = allocator, .atoms = out };
}

fn makeAtom(
    is_het: bool,
    element: u8,
    formal_charge: i8,
    atom_name: []const u8,
    comp_id: []const u8,
    chain_id: []const u8,
    resseq: i32,
    ins_code: u8,
    pos: [3]f32,
) Atom {
    var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
    const an_len = @min(atom_name.len, 4);
    @memcpy(an[0..an_len], atom_name[0..an_len]);
    var ci: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };
    const ci_len = @min(comp_id.len, 8);
    @memcpy(ci[0..ci_len], comp_id[0..ci_len]);
    var ch: [4]u8 = .{ ' ', ' ', ' ', ' ' };
    const ch_len = @min(chain_id.len, 4);
    @memcpy(ch[0..ch_len], chain_id[0..ch_len]);
    return .{
        .is_het = is_het,
        .element = element,
        .formal_charge = formal_charge,
        .atom_name = an,
        .atom_name_len = @intCast(an_len),
        .comp_id = ci,
        .comp_id_len = @intCast(ci_len),
        .chain_id = ch,
        .chain_id_len = @intCast(ch_len),
        .resseq = resseq,
        .ins_code = ins_code,
        .pos = pos,
    };
}

pub fn readStructureFile(allocator: Allocator, io: std.Io, path: []const u8) !Structure {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);

    if (std.ascii.endsWithIgnoreCase(path, ".xyz")) {
        return parseXyz(allocator, raw);
    } else if (std.ascii.endsWithIgnoreCase(path, ".sdf") or std.ascii.endsWithIgnoreCase(path, ".mol")) {
        return parseSdf(allocator, raw);
    } else if (std.ascii.endsWithIgnoreCase(path, ".pdb") or std.ascii.endsWithIgnoreCase(path, ".ent")) {
        return parsePdb(allocator, raw);
    }
    return parseCif(allocator, raw);
}

pub fn parseXyz(allocator: Allocator, text: []const u8) !Structure {
    var diag: zchem.xyz.Diagnostic = .{};
    var frame = try zchem.xyz.parseFrame(allocator, text, &diag);
    defer frame.deinit(allocator);
    const atoms = try allocator.alloc(Atom, frame.atomic_nums.len);
    for (0..frame.atomic_nums.len) |i| {
        const z = frame.atomic_nums[i];
        const sym = zchem.element.get(z).symbol;
        const c = frame.coords[i];
        atoms[i] = makeAtom(true, z, 0, sym, "MOL", "A", 1, ' ', .{
            @floatCast(c[0]),
            @floatCast(c[1]),
            @floatCast(c[2]),
        });
    }
    return .{ .allocator = allocator, .atoms = atoms };
}

pub fn parseSdf(allocator: Allocator, text: []const u8) !Structure {
    var mol = try zchem.parseMolfile(allocator, text, .{ .sanitize = false, .remove_hs = false });
    defer mol.deinit();
    const coords = mol.coords orelse return error.NoCoordinates;
    const atoms = try allocator.alloc(Atom, mol.atoms.items.len);
    for (mol.atoms.items, 0..) |a, i| {
        const sym = zchem.element.get(a.atomic_num).symbol;
        const c = coords[i];
        atoms[i] = makeAtom(true, a.atomic_num, a.formal_charge, sym, "LIG", "A", 1, ' ', .{
            @floatCast(c[0]),
            @floatCast(c[1]),
            @floatCast(c[2]),
        });
    }
    return .{ .allocator = allocator, .atoms = atoms };
}

pub fn parsePdb(allocator: Allocator, text: []const u8) !Structure {
    var atoms: std.ArrayList(Atom) = .empty;
    errdefer atoms.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    var seen_model = false;
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (std.mem.startsWith(u8, line, "ENDMDL")) {
            if (seen_model) break;
            continue;
        }
        if (std.mem.startsWith(u8, line, "MODEL")) {
            if (seen_model) break;
            seen_model = true;
            continue;
        }
        const is_atom = std.mem.startsWith(u8, line, "ATOM  ");
        const is_het = std.mem.startsWith(u8, line, "HETATM");
        if (!is_atom and !is_het) continue;
        if (line.len < 54) continue;

        const alt = line[16];
        if (alt != ' ' and alt != 'A' and alt != '1') continue;

        const aname = std.mem.trim(u8, line[12..16], " ");
        const comp = std.mem.trim(u8, line[17..20], " ");
        if (isWater(comp)) continue;

        const ch_raw = if (line[21] == ' ') "A" else line[21..22];
        const resseq = std.fmt.parseInt(i32, std.mem.trim(u8, line[22..26], " "), 10) catch 1;
        const ins_ch: u8 = if (line.len > 26 and line[26] != ' ') line[26] else ' ';
        const x = std.fmt.parseFloat(f32, std.mem.trim(u8, line[30..38], " ")) catch continue;
        const y = std.fmt.parseFloat(f32, std.mem.trim(u8, line[38..46], " ")) catch continue;
        const z = std.fmt.parseFloat(f32, std.mem.trim(u8, line[46..54], " ")) catch continue;
        const elem_str = if (line.len >= 78) line[76..78] else "";
        const elem = parseElement(elem_str, aname);
        const eff_het = is_het and !isPolymerComp(comp);
        try atoms.append(allocator, makeAtom(eff_het, elem, 0, aname, comp, ch_raw, resseq, ins_ch, .{ x, y, z }));
    }
    return .{ .allocator = allocator, .atoms = try atoms.toOwnedSlice(allocator) };
}

fn nextCifToken(line: []const u8, pos: *usize) ?[]const u8 {
    var i = pos.*;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t' or line[i] == '\r')) i += 1;
    if (i >= line.len or line[i] == '#') {
        pos.* = line.len;
        return null;
    }
    if (line[i] == '\'' or line[i] == '"') {
        const q = line[i];
        i += 1;
        const start = i;
        while (i < line.len) : (i += 1) {
            if (line[i] == q and (i + 1 == line.len or line[i + 1] == ' ' or line[i + 1] == '\t' or line[i + 1] == '\r')) {
                const tok = line[start..i];
                pos.* = i + 1;
                return tok;
            }
        }
        pos.* = line.len;
        return line[start..];
    }
    const start = i;
    while (i < line.len and line[i] != ' ' and line[i] != '\t' and line[i] != '\r') i += 1;
    pos.* = i;
    return line[start..i];
}

pub fn parseCif(allocator: Allocator, text: []const u8) !Structure {
    var atoms: std.ArrayList(Atom) = .empty;
    errdefer atoms.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    var in_loop = false;
    var in_atom_site = false;
    var reading_rows = false;
    var n_cols: usize = 0;

    var col_group: ?usize = null;
    var col_elem: ?usize = null;
    var col_atom: ?usize = null;
    var col_auth_atom: ?usize = null;
    var col_alt: ?usize = null;
    var col_comp: ?usize = null;
    var col_asym: ?usize = null;
    var col_auth_asym: ?usize = null;
    var col_seq: ?usize = null;
    var col_auth_seq: ?usize = null;
    var col_ins: ?usize = null;
    var col_x: ?usize = null;
    var col_y: ?usize = null;
    var col_z: ?usize = null;
    var col_model: ?usize = null;
    var first_model: ?[]const u8 = null;

    var cols: [128][]const u8 = undefined;

    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;

        if (std.mem.eql(u8, line, "loop_")) {
            if (reading_rows and in_atom_site) break;
            in_loop = true;
            in_atom_site = false;
            reading_rows = false;
            n_cols = 0;
            continue;
        }
        if (line[0] == '#') {
            if (reading_rows and in_atom_site) break;
            in_loop = false;
            continue;
        }
        if (in_loop and line[0] == '_') {
            if (std.mem.startsWith(u8, line, "_atom_site.")) {
                in_atom_site = true;
                const field = line["_atom_site.".len..];
                if (std.mem.eql(u8, field, "group_PDB")) col_group = n_cols else if (std.mem.eql(u8, field, "type_symbol")) col_elem = n_cols else if (std.mem.eql(u8, field, "label_atom_id")) col_atom = n_cols else if (std.mem.eql(u8, field, "auth_atom_id")) col_auth_atom = n_cols else if (std.mem.eql(u8, field, "label_alt_id")) col_alt = n_cols else if (std.mem.eql(u8, field, "label_comp_id")) col_comp = n_cols else if (std.mem.eql(u8, field, "label_asym_id")) col_asym = n_cols else if (std.mem.eql(u8, field, "auth_asym_id")) col_auth_asym = n_cols else if (std.mem.eql(u8, field, "label_seq_id")) col_seq = n_cols else if (std.mem.eql(u8, field, "auth_seq_id")) col_auth_seq = n_cols else if (std.mem.eql(u8, field, "pdbx_PDB_ins_code")) col_ins = n_cols else if (std.mem.eql(u8, field, "Cartn_x")) col_x = n_cols else if (std.mem.eql(u8, field, "Cartn_y")) col_y = n_cols else if (std.mem.eql(u8, field, "Cartn_z")) col_z = n_cols else if (std.mem.eql(u8, field, "pdbx_PDB_model_num")) col_model = n_cols;
            }
            n_cols += 1;
            continue;
        }

        if (in_loop and in_atom_site) {
            if (line[0] == '_' or std.mem.startsWith(u8, line, "data_")) break;
            reading_rows = true;
            var pos: usize = 0;
            var c: usize = 0;
            while (c < n_cols and c < cols.len) {
                const tok = nextCifToken(line, &pos) orelse break;
                cols[c] = tok;
                c += 1;
            }
            if (c < n_cols) continue;

            if (col_model) |cm| {
                if (first_model == null) first_model = cols[cm];
                if (!std.mem.eql(u8, cols[cm], first_model.?)) continue;
            }
            if (col_alt) |ca| {
                const alt = cols[ca];
                if (!std.mem.eql(u8, alt, ".") and !std.mem.eql(u8, alt, "?") and !std.mem.eql(u8, alt, "A")) continue;
            }
            const comp = if (col_comp) |cc| cols[cc] else continue;
            if (isWater(comp)) continue;

            const aname = if (col_atom) |ca| cols[ca] else if (col_auth_atom) |ca| cols[ca] else continue;
            const elem_str = if (col_elem) |ce| cols[ce] else "";
            const elem = parseElement(elem_str, aname);

            const group = if (col_group) |cg| cols[cg] else "ATOM";
            const is_het_raw = std.mem.eql(u8, group, "HETATM");
            const asym_str = if (col_auth_asym) |ca| cols[ca] else if (col_asym) |ca| cols[ca] else "A";

            var resseq: i32 = 1;
            if (col_seq) |cs| {
                resseq = std.fmt.parseInt(i32, cols[cs], 10) catch blk: {
                    if (col_auth_seq) |cas| break :blk std.fmt.parseInt(i32, cols[cas], 10) catch 1;
                    break :blk 1;
                };
            } else if (col_auth_seq) |cas| {
                resseq = std.fmt.parseInt(i32, cols[cas], 10) catch 1;
            }

            const x = if (col_x) |cx| (std.fmt.parseFloat(f32, cols[cx]) catch continue) else continue;
            const y = if (col_y) |cy| (std.fmt.parseFloat(f32, cols[cy]) catch continue) else continue;
            const z = if (col_z) |cz| (std.fmt.parseFloat(f32, cols[cz]) catch continue) else continue;

            var ins: u8 = ' ';
            if (col_ins) |ci| {
                const is = cols[ci];
                if (is.len > 0 and is[0] != '.' and is[0] != '?') ins = is[0];
            }
            const eff_het = is_het_raw and !isPolymerComp(comp);
            try atoms.append(allocator, makeAtom(eff_het, elem, 0, aname, comp, asym_str, resseq, ins, .{ x, y, z }));
        }
    }
    return .{ .allocator = allocator, .atoms = try atoms.toOwnedSlice(allocator) };
}

pub const PocketSplit = struct {
    allocator: Allocator,
    complex: Structure,
    pocket: Structure,
    ligand: Structure,
    /// Indices into `complex.atoms` marking ligand atoms (`true`).
    is_ligand: []bool,
    /// Number of neutral `HCAP` hydrogens placed on severed N/C peptide bonds.
    n_caps_added: usize = 0,

    pub fn deinit(self: *PocketSplit) void {
        self.allocator.free(self.is_ligand);
        self.ligand.deinit();
        self.pocket.deinit();
        self.complex.deinit();
        self.* = undefined;
    }
};

const ResKey = struct {
    chain: [4]u8,
    chain_len: u8,
    comp: [8]u8,
    comp_len: u8,
    resseq: i32,
    ins: u8,
};

fn sameResidue(a: *const Atom, b: *const Atom) bool {
    return a.resseq == b.resseq and
        a.ins_code == b.ins_code and
        std.mem.eql(u8, a.chainId(), b.chainId()) and
        std.mem.eql(u8, a.compId(), b.compId());
}

/// Extract ligand atoms matching `ligand_sel` (chain ID or 3-letter comp/resname)
/// and complete receptor residues having any atom within `pocket_radius` Å of any ligand atom.
pub fn extractPocket(
    allocator: Allocator,
    full: *const Structure,
    ligand_sel: []const u8,
    pocket_radius: f32,
) !PocketSplit {
    return extractPocketOpts(allocator, full, ligand_sel, pocket_radius, false);
}

fn isKeptRes(keep_res: []const ResKey, a: *const Atom) bool {
    for (keep_res) |kr| {
        if (kr.resseq == a.resseq and kr.ins == a.ins_code and
            std.mem.eql(u8, kr.chain[0..kr.chain_len], a.chainId()) and
            std.mem.eql(u8, kr.comp[0..kr.comp_len], a.compId()))
        {
            return true;
        }
    }
    return false;
}

/// Same as `extractPocket`, with optional neutral H-capping (`HCAP`) on severed
/// N (`1.01 Å` along `N -> prev.C`) and C (`1.09 Å` along `C -> next.N`) peptide
/// bonds so sliced binding pockets contain zero dangling backbone radicals.
pub fn extractPocketOpts(
    allocator: Allocator,
    full: *const Structure,
    ligand_sel: []const u8,
    pocket_radius: f32,
    cap_termini: bool,
) !PocketSplit {
    var lig_atoms: std.ArrayList(Atom) = .empty;
    errdefer lig_atoms.deinit(allocator);
    var rec_indices: std.ArrayList(usize) = .empty;
    defer rec_indices.deinit(allocator);

    for (full.atoms, 0..) |*a, i| {
        const match_chain = std.ascii.eqlIgnoreCase(a.chainId(), ligand_sel);
        const match_comp = std.ascii.eqlIgnoreCase(a.compId(), ligand_sel);
        if (match_chain or match_comp) {
            try lig_atoms.append(allocator, a.*);
        } else {
            try rec_indices.append(allocator, i);
        }
    }
    if (lig_atoms.items.len == 0) return error.LigandNotFound;

    const r2 = pocket_radius * pocket_radius;
    var keep_res: std.ArrayList(ResKey) = .empty;
    defer keep_res.deinit(allocator);

    for (rec_indices.items) |ri| {
        const ra = &full.atoms[ri];
        var close = false;
        for (lig_atoms.items) |*la| {
            const dx = ra.pos[0] - la.pos[0];
            const dy = ra.pos[1] - la.pos[1];
            const dz = ra.pos[2] - la.pos[2];
            if (dx * dx + dy * dy + dz * dz <= r2) {
                close = true;
                break;
            }
        }
        if (!close) continue;
        if (!isKeptRes(keep_res.items, ra)) {
            try keep_res.append(allocator, .{
                .chain = ra.chain_id,
                .chain_len = ra.chain_id_len,
                .comp = ra.comp_id,
                .comp_len = ra.comp_id_len,
                .resseq = ra.resseq,
                .ins = ra.ins_code,
            });
        }
    }

    var pocket_atoms: std.ArrayList(Atom) = .empty;
    errdefer pocket_atoms.deinit(allocator);
    for (rec_indices.items) |ri| {
        const ra = &full.atoms[ri];
        if (isKeptRes(keep_res.items, ra)) {
            try pocket_atoms.append(allocator, ra.*);
        }
    }

    // Place neutral H caps on severed peptide bonds (N <-> prev.C, C <-> next.N)
    var n_caps: usize = 0;
    if (cap_termini) {
        const base_len = pocket_atoms.items.len;
        for (0..base_len) |pi| {
            const pa = pocket_atoms.items[pi];
            if (pa.is_het) continue;
            const an = pa.atomName();
            const is_n = std.mem.eql(u8, an, "N");
            const is_c = std.mem.eql(u8, an, "C");
            if (!is_n and !is_c) continue;
            const target_name = if (is_n) "C" else "N";
            const cap_len: f32 = if (is_n) 1.01 else 1.09;
            for (rec_indices.items) |ri| {
                const oa = &full.atoms[ri];
                if (oa.is_het) continue;
                if (!std.mem.eql(u8, oa.chainId(), pa.chainId())) continue;
                if (!std.mem.eql(u8, oa.atomName(), target_name)) continue;
                if (sameResidue(&pa, oa)) continue;
                if (isKeptRes(keep_res.items, oa)) continue;
                const dx = oa.pos[0] - pa.pos[0];
                const dy = oa.pos[1] - pa.pos[1];
                const dz = oa.pos[2] - pa.pos[2];
                const d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0.8 * 0.8 and d2 < 2.0 * 2.0) {
                    const inv_d = 1.0 / @sqrt(d2);
                    const cap_pos: [3]f32 = .{
                        pa.pos[0] + dx * inv_d * cap_len,
                        pa.pos[1] + dy * inv_d * cap_len,
                        pa.pos[2] + dz * inv_d * cap_len,
                    };
                    try pocket_atoms.append(allocator, makeAtom(false, 1, 0, "HCAP", pa.compId(), pa.chainId(), pa.resseq, pa.ins_code, cap_pos));
                    n_caps += 1;
                    break;
                }
            }
        }
    }

    const n_pocket = pocket_atoms.items.len;
    const n_lig = lig_atoms.items.len;
    const complex_atoms = try allocator.alloc(Atom, n_pocket + n_lig);
    errdefer allocator.free(complex_atoms);
    @memcpy(complex_atoms[0..n_pocket], pocket_atoms.items);
    @memcpy(complex_atoms[n_pocket..], lig_atoms.items);

    const is_lig = try allocator.alloc(bool, n_pocket + n_lig);
    @memset(is_lig[0..n_pocket], false);
    @memset(is_lig[n_pocket..], true);

    return .{
        .allocator = allocator,
        .complex = .{ .allocator = allocator, .atoms = complex_atoms },
        .pocket = .{ .allocator = allocator, .atoms = try pocket_atoms.toOwnedSlice(allocator) },
        .ligand = .{ .allocator = allocator, .atoms = try lig_atoms.toOwnedSlice(allocator) },
        .is_ligand = is_lig,
        .n_caps_added = n_caps,
    };
}

/// Eisenberg-McLachlan (1986) empirical atomic solvation energy (`kcal/mol`)
/// computed via Shrake-Rupley SASA from `zchem.sasa`.
///
/// Atomic solvation parameters (cal / (mol * Å^2)):
///   C (apolar): +16  | N, O, P (polar): -6  | S: +21  | Halogens: +16  | H: 0
pub fn computeSasaSolvationKcal(
    allocator: Allocator,
    atomic_numbers: []const u8,
    coords: []const f32,
) !struct { g_solv_kcal: f64, total_sasa: f64, polar_sasa: f64, apolar_sasa: f64 } {
    const n = atomic_numbers.len;
    if (n == 0) return .{ .g_solv_kcal = 0.0, .total_sasa = 0.0, .polar_sasa = 0.0, .apolar_sasa = 0.0 };

    var mol = zchem.Mol.init(allocator);
    defer mol.deinit();
    const c64 = try allocator.alloc(zchem.mol.Coord, n);
    defer allocator.free(c64);
    for (0..n) |i| {
        _ = try mol.addAtom(.{ .atomic_num = atomic_numbers[i], .no_implicit = true });
        c64[i] = .{ coords[i * 3 + 0], coords[i * 3 + 1], coords[i * 3 + 2] };
    }
    try mol.setCoords(c64, true);

    const radii = try zchem.sasa.vdwRadii(allocator, &mol);
    defer allocator.free(radii);
    // Use heavy-atom radii (Eisenberg-McLachlan parameterization omits explicit H spheres).
    for (atomic_numbers, 0..) |z, i| {
        if (z == 1) radii[i] = 0.0;
    }

    var sasa_res = try zchem.sasa.compute(allocator, &mol, radii, .{
        .probe_radius = 1.4,
        .n_points = 100,
    });
    defer sasa_res.deinit();

    var g_solv: f64 = 0.0;
    for (atomic_numbers, 0..) |z, i| {
        const asp_kcal: f64 = switch (z) {
            6, 9, 17, 35, 53 => 0.016, // apolar C / halogens
            7, 8, 15 => -0.006, // polar N / O / P
            16 => 0.021, // S
            1 => 0.0,
            else => 0.0,
        };
        g_solv += sasa_res.atoms[i] * asp_kcal;
    }
    return .{
        .g_solv_kcal = g_solv,
        .total_sasa = sasa_res.total,
        .polar_sasa = sasa_res.polar,
        .apolar_sasa = sasa_res.apolar,
    };
}

pub fn writeXyzFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    atomic_numbers: []const u8,
    coords: []const f32,
    comment: []const u8,
) !void {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.print("{d}\n{s}\n", .{ atomic_numbers.len, comment });
    for (0..atomic_numbers.len) |i| {
        const sym = zchem.element.get(atomic_numbers[i]).symbol;
        try w.print("{s:<3} {d:14.6} {d:14.6} {d:14.6}\n", .{
            sym,
            coords[i * 3 + 0],
            coords[i * 3 + 1],
            coords[i * 3 + 2],
        });
    }
    const bytes = try aw.toOwnedSlice();
    defer allocator.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

pub fn writeCifFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    s: *const Structure,
) !void {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(
        \\data_zmlip
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.pdbx_PDB_model_num
        \\
    );
    for (s.atoms, 0..) |*a, i| {
        const grp = if (a.is_het) "HETATM" else "ATOM";
        const sym = zchem.element.get(a.element).symbol;
        try w.print("{s} {d} {s} {s} {s} {s} {d} {d:.4} {d:.4} {d:.4} 1\n", .{
            grp,
            i + 1,
            sym,
            a.atomName(),
            a.compId(),
            a.chainId(),
            a.resseq,
            a.pos[0],
            a.pos[1],
            a.pos[2],
        });
    }
    const bytes = try aw.toOwnedSlice();
    defer allocator.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

test "parseXyz preserves hydrogens and parsePdb extracts ligand pocket" {
    const alloc = std.testing.allocator;
    const xyz_txt =
        \\3
        \\water
        \\O 0.0 0.0 0.0
        \\H 0.96 0.0 0.0
        \\H -0.24 0.93 0.0
        \\
    ;
    var s_xyz = try parseXyz(alloc, xyz_txt);
    defer s_xyz.deinit();
    try std.testing.expectEqual(@as(usize, 3), s_xyz.atoms.len);
    try std.testing.expectEqual(@as(u8, 8), s_xyz.atoms[0].element);
    try std.testing.expectEqual(@as(u8, 1), s_xyz.atoms[1].element);

    const pdb_txt =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
        \\ATOM      3  N   GLY A   2      20.000   0.000   0.000  1.00 20.00           N
        \\HETATM    4  C1  LIG B   1       3.000   0.000   0.000  1.00 20.00           C
        \\END
        \\
    ;
    var s_pdb = try parsePdb(alloc, pdb_txt);
    defer s_pdb.deinit();
    var split = try extractPocket(alloc, &s_pdb, "LIG", 5.0);
    defer split.deinit();
    try std.testing.expectEqual(@as(usize, 1), split.ligand.atoms.len);
    try std.testing.expectEqual(@as(usize, 2), split.pocket.atoms.len);
    try std.testing.expectEqual(@as(usize, 3), split.complex.atoms.len);
}
