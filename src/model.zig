//! Unified MLIP model wrapper auto-detecting `orb-v3` (`Orb-Mol`),
//! `aimnet2` (`isayevlab/aimnet2-wb97m-d3`), and `mace` (`EGRET_1S` / `MACE-OFF23-small`)
//! from SafeTensors metadata.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const orb = @import("orb.zig");
const aimnet2 = @import("aimnet2.zig");
const mace = @import("mace.zig");

pub const Family = enum {
    orb,
    aimnet2,
    mace,
};

pub const Model = union(Family) {
    orb: orb.OrbModel,
    aimnet2: aimnet2.Aimnet2Model,
    mace: mace.MaceModel,

    pub fn load(allocator: Allocator, weights_path: []const u8, backend: orb.Backend) !Model {
        const fam = try detectFamily(allocator, weights_path);
        return switch (fam) {
            .orb => .{ .orb = try orb.OrbModel.load(allocator, weights_path, backend) },
            .aimnet2 => .{ .aimnet2 = try aimnet2.Aimnet2Model.load(allocator, weights_path, backend) },
            .mace => .{ .mace = try mace.MaceModel.load(allocator, weights_path, backend) },
        };
    }

    pub fn detectFamily(allocator: Allocator, weights_path: []const u8) !Family {
        var store = try st.Store.open(allocator, weights_path);
        defer store.deinit();
        if (store.getMeta("model_family")) |mf| {
            if (std.mem.eql(u8, mf, "aimnet2")) return .aimnet2;
            if (std.mem.eql(u8, mf, "mace")) return .mace;
            if (std.mem.eql(u8, mf, "orb")) return .orb;
        }
        if (store.get("afv.weight") != null and store.get("conv_a.agh") != null) return .aimnet2;
        if (store.get("prod.0.u3_val") != null) return .mace;
        return .orb;
    }

    pub fn deinit(self: *Model) void {
        switch (self.*) {
            .orb => |*m| m.deinit(),
            .aimnet2 => |*m| m.deinit(),
            .mace => |*m| m.deinit(),
        }
    }

    pub fn modelTypeLabel(self: *const Model) []const u8 {
        return switch (self.*) {
            .orb => |*m| switch (m.cfg.model_type) {
                .direct => "orb-v3-direct",
                .conservative => "orb-v3-conservative",
            },
            .aimnet2 => "aimnet2-wb97m-d3",
            .mace => |*m| m.modelTypeLabel(),
        };
    }

    pub fn backendName(self: *const Model) []const u8 {
        return switch (self.*) {
            .orb => |*m| m.backendName(),
            .aimnet2 => |*m| m.backendName(),
            .mace => |*m| m.backendName(),
        };
    }

    pub fn eval(
        self: *const Model,
        atomic_numbers: []const u8,
        coords: []const f32,
        opts: orb.EvalOptions,
    ) !orb.EvalResult {
        return switch (self.*) {
            .orb => |*m| m.eval(atomic_numbers, coords, opts),
            .aimnet2 => |*m| m.eval(atomic_numbers, coords, opts),
            .mace => |*m| m.eval(atomic_numbers, coords, opts),
        };
    }
};
