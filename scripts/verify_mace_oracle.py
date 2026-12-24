#!/usr/bin/env python3
"""Verify `zmlip` pure-Zig MACE (`EGRET_1S` / `MACE-OFF23-small`) implementation
against official PyTorch / TorchScript oracle.
"""
import argparse
import json
import os
import subprocess
import tempfile
import numpy as np
import torch


def write_xyz(path: str, numbers: list[int], coords: np.ndarray) -> None:
    sym = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
    with open(path, "w") as f:
        f.write(f"{len(numbers)}\ntest\n")
        for z, (x, y, zc) in zip(numbers, coords):
            f.write(f"{sym[z]} {x:.8f} {y:.8f} {zc:.8f}\n")


def run_zmlip(zmlip_bin: str, weights: str, xyz: str, backend: str) -> dict:
    cmd = [zmlip_bin, "eval", "--input", xyz, "--weights", weights, "--forces", f"--{backend}", "--json"]
    return json.loads(subprocess.check_output(cmd, text=True))


def make_data_dict(numbers: list[int], coords: np.ndarray, z_table: list[int], r_max: float, dtype: torch.dtype):
    n = len(numbers)
    pos = torch.tensor(coords, dtype=dtype, requires_grad=True)
    node_attrs = torch.zeros((n, len(z_table)), dtype=dtype)
    z2i = {z: i for i, z in enumerate(z_table)}
    for i, z in enumerate(numbers):
        node_attrs[i, z2i[z]] = 1.0
    senders, receivers = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = float(np.linalg.norm(coords[j] - coords[i]))
            if d < r_max:
                senders.append(i)
                receivers.append(j)
    edge_index = torch.tensor([senders, receivers], dtype=torch.long)
    shifts = torch.zeros((len(senders), 3), dtype=dtype)
    unit_shifts = torch.zeros((len(senders), 3), dtype=dtype)
    batch = torch.zeros((n,), dtype=torch.long)
    ptr = torch.tensor([0, n], dtype=torch.long)
    cell = torch.zeros((3, 3), dtype=dtype)
    return {
        "positions": pos,
        "node_attrs": node_attrs,
        "edge_index": edge_index,
        "shifts": shifts,
        "unit_shifts": unit_shifts,
        "batch": batch,
        "ptr": ptr,
        "cell": cell,
    }


def test_cases():
    return [
        ("water", [8, 1, 1], np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=np.float32)),
        (
            "ethanol",
            [6, 6, 8, 1, 1, 1, 1, 1, 1],
            np.array([
                [0.000, 0.000, 0.000], [1.520, 0.000, 0.000], [2.050, 1.320, 0.000],
                [-0.390, 1.020, 0.000], [-0.390, -0.510, 0.880], [-0.390, -0.510, -0.880],
                [1.910, -0.540, 0.880], [1.910, -0.540, -0.880], [3.010, 1.300, 0.000],
            ], dtype=np.float32),
        ),
        (
            "aspirin",
            [6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 6, 6, 8, 1, 1, 1, 1, 1, 1, 1, 1],
            np.array([
                [0.00, 0.00, 0.00], [1.40, 0.00, 0.00], [2.10, 1.21, 0.00],
                [1.40, 2.42, 0.00], [0.00, 2.42, 0.00], [-0.70, 1.21, 0.00],
                [-0.75, -1.28, 0.00], [-1.96, -1.28, 0.00], [0.02, -2.38, 0.00],
                [2.10, -1.19, 0.00], [3.46, -1.26, 0.00], [4.08, -2.62, 0.00],
                [4.07, -0.22, 0.00], [3.18, 1.21, 0.00], [1.94, 3.36, 0.00],
                [-0.54, 3.36, 0.00], [-1.78, 1.21, 0.00], [-0.50, -3.22, 0.00],
                [3.77, -3.19, 0.89], [3.77, -3.19, -0.89], [5.17, -2.54, 0.00],
            ], dtype=np.float32),
        ),
        (
            "chlorobenzene",
            [6, 6, 6, 6, 6, 6, 17, 1, 1, 1, 1, 1],
            np.array([
                [0.00, 0.00, 0.00], [1.40, 0.00, 0.00], [2.10, 1.21, 0.00],
                [1.40, 2.42, 0.00], [0.00, 2.42, 0.00], [-0.70, 1.21, 0.00],
                [-0.87, -1.51, 0.00], [1.94, -0.94, 0.00], [3.18, 1.21, 0.00],
                [1.94, 3.36, 0.00], [-0.54, 3.36, 0.00], [-1.78, 1.21, 0.00],
            ], dtype=np.float32),
        ),
        (
            "cysteine",
            [7, 6, 6, 8, 8, 6, 16, 1, 1, 1, 1, 1, 1, 1],
            np.array([
                [0.00, 0.00, 0.00], [1.49, 0.00, 0.00], [2.05, 1.42, 0.00],
                [1.26, 2.39, 0.00], [3.29, 1.50, 0.00], [2.05, -0.78, 1.21],
                [1.52, -2.52, 1.18], [-0.35, 0.51, 0.80], [-0.35, 0.51, -0.80],
                [-0.35, -0.95, 0.00], [1.82, -0.52, -0.89], [1.70, -0.32, 2.13],
                [3.14, -0.76, 1.20], [2.49, -2.99, 1.98],
            ], dtype=np.float32),
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zmlip", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pocket", default=None)
    args = ap.parse_args()

    try:
        m = torch.load(args.model, map_location="cpu", weights_only=False)
    except Exception:
        m = torch.jit.load(args.model, map_location="cpu")
    inner = m.inner if hasattr(m, "inner") else m
    sd = inner.state_dict()
    dtype = next(iter(v.dtype for v in sd.values() if v.is_floating_point()))
    z_table = sd["atomic_numbers"].tolist()
    r_max = float(sd["r_max"])

    cases = test_cases()
    if args.pocket and os.path.exists(args.pocket):
        sym2z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
        lines = open(args.pocket).read().splitlines()
        n = int(lines[0])
        zs, cs = [], []
        for ln in lines[2 : 2 + n]:
            parts = ln.split()
            if parts[0] in sym2z:
                zs.append(sym2z[parts[0]])
                cs.append([float(parts[1]), float(parts[2]), float(parts[3])])
        cases.append((f"pocket({len(zs)}a)", zs, np.array(cs, dtype=np.float32)))

    print(f"=== Oracle: {os.path.basename(args.model)} (dtype={dtype}, r_max={r_max}) ===")
    print(f"{'Molecule':16s} {'N':>4s} {'E_pt (eV)':>14s} {'|dE_tot|':>10s} {'|dE_int|':>10s} {'F_max_cpu':>10s} {'F_rmse_cpu':>10s} {'cpu_ms':>7s}")
    max_de = 0.0
    max_de_int = 0.0
    max_frmse = 0.0
    with tempfile.TemporaryDirectory() as td:
        for name, zs, coords in cases:
            xyz = os.path.join(td, f"{name}.xyz")
            write_xyz(xyz, zs, coords)
            data = make_data_dict(zs, coords, z_table, r_max, dtype)
            out = inner(data, compute_force=True)
            e_pt = float(out["energy"].detach().item())
            e_int_pt = float(out["interaction_energy"].detach().item())
            f_pt = out["forces"].detach().cpu().numpy()

            zc = run_zmlip(args.zmlip, args.weights, xyz, "cpu")
            de_c = abs(zc["energy_ev"] - e_pt)
            de_int_c = abs(zc["interaction_energy_ev"] - e_int_pt)
            fc = np.array(zc["forces"])
            fd_c = np.abs(fc - f_pt)
            f_max = float(fd_c.max())
            f_rmse = float(np.sqrt((fd_c ** 2).mean()))
            max_de = max(max_de, de_c)
            max_de_int = max(max_de_int, de_int_c)
            max_frmse = max(max_frmse, f_rmse)
            print(f"{name:16s} {len(zs):4d} {e_pt:14.6f} {de_c:10.2e} {de_int_c:10.2e} {f_max:10.2e} {f_rmse:10.2e} {zc['elapsed_ms']:7.2f}")

        # Central finite-difference check on water & ethanol
        print("\nFinite-difference force check (central, eps=1e-3 A):")
        eps = 1e-3
        for name, zs, coords in cases[:2]:
            xyz = os.path.join(td, f"{name}_fd.xyz")
            write_xyz(xyz, zs, coords)
            f_an = np.array(run_zmlip(args.zmlip, args.weights, xyz, "cpu")["forces"])
            f_fd = np.zeros_like(f_an)
            for i in range(len(zs)):
                for d in range(3):
                    cp = coords.copy()
                    cp[i, d] += eps
                    write_xyz(xyz, zs, cp)
                    ep = run_zmlip(args.zmlip, args.weights, xyz, "cpu")["energy_ev"]
                    cm = coords.copy()
                    cm[i, d] -= eps
                    write_xyz(xyz, zs, cm)
                    em = run_zmlip(args.zmlip, args.weights, xyz, "cpu")["energy_ev"]
                    f_fd[i, d] = -(ep - em) / (2.0 * eps)
            diff = np.abs(f_an - f_fd)
            print(f"  {name}: max |F_vjp - F_fd| = {diff.max():.2e} eV/A, RMSE = {np.sqrt((diff**2).mean()):.2e} eV/A")

    print(f"\nSummary: max |dE_tot| = {max_de:.2e} eV, max |dE_int| = {max_de_int:.2e} eV, max F_rmse = {max_frmse:.2e} eV/A")


if __name__ == "__main__":
    main()
