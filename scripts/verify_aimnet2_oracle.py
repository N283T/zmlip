#!/usr/bin/env python3
"""Verify `zmlip` pure-Zig + Metal AIMNet2 implementation against official
`aimnet.calculators.AIMNet2Calculator` (`isayevlab/aimnet2-wb97m-d3`, member 0).
"""
import argparse
import json
import os
import subprocess
import tempfile
import numpy as np
import torch
from aimnet.calculators import AIMNet2Calculator


def write_xyz(path: str, numbers: list[int], coords: np.ndarray) -> None:
    sym = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 33: "As", 34: "Se", 35: "Br", 53: "I"}
    with open(path, "w") as f:
        f.write(f"{len(numbers)}\ntest\n")
        for z, (x, y, zc) in zip(numbers, coords):
            f.write(f"{sym[z]} {x:.8f} {y:.8f} {zc:.8f}\n")


def run_zmlip(zmlip_bin: str, weights: str, xyz: str, charge: float, backend: str) -> dict:
    cmd = [zmlip_bin, "eval", "--input", xyz, "--weights", weights, "--charge", str(charge), "--forces", f"--{backend}", "--json"]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def test_cases():
    return [
        (
            "water",
            [8, 1, 1],
            np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=np.float32),
            0.0,
        ),
        (
            "ethanol",
            [6, 6, 8, 1, 1, 1, 1, 1, 1],
            np.array([
                [0.000, 0.000, 0.000],
                [1.520, 0.000, 0.000],
                [2.050, 1.320, 0.000],
                [-0.390, 1.020, 0.000],
                [-0.390, -0.510, 0.880],
                [-0.390, -0.510, -0.880],
                [1.910, -0.540, 0.880],
                [1.910, -0.540, -0.880],
                [3.010, 1.300, 0.000],
            ], dtype=np.float32),
            0.0,
        ),
        (
            "acetate(-1)",
            [6, 6, 8, 8, 1, 1, 1],
            np.array([
                [0.000, 0.000, 0.000],
                [1.530, 0.000, 0.000],
                [2.120, 1.110, 0.000],
                [2.120, -1.110, 0.000],
                [-0.380, 1.020, 0.000],
                [-0.380, -0.510, 0.890],
                [-0.380, -0.510, -0.890],
            ], dtype=np.float32),
            -1.0,
        ),
        (
            "ammonium(+1)",
            [7, 1, 1, 1, 1],
            np.array([
                [0.000, 0.000, 0.000],
                [0.590, 0.590, 0.590],
                [-0.590, -0.590, 0.590],
                [-0.590, 0.590, -0.590],
                [0.590, -0.590, -0.590],
            ], dtype=np.float32),
            1.0,
        ),
        (
            "cysteine_zwit",
            [7, 6, 6, 8, 8, 6, 16, 1, 1, 1, 1, 1, 1, 1],
            np.array([
                [0.00, 0.00, 0.00],
                [1.49, 0.00, 0.00],
                [2.05, 1.42, 0.00],
                [1.26, 2.39, 0.00],
                [3.29, 1.50, 0.00],
                [2.05, -0.78, 1.21],
                [1.52, -2.52, 1.18],
                [-0.35, 0.51, 0.80],
                [-0.35, 0.51, -0.80],
                [-0.35, -0.95, 0.00],
                [1.82, -0.52, -0.89],
                [1.70, -0.32, 2.13],
                [3.14, -0.76, 1.20],
                [2.49, -2.99, 1.98],
            ], dtype=np.float32),
            0.0,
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
            0.0,
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zmlip", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--repo", default="isayevlab/aimnet2-wb97m-d3")
    ap.add_argument("--pocket", default=None, help="Optional pocket XYZ (e.g. protonated pocket)")
    args = ap.parse_args()

    calc = AIMNet2Calculator(args.repo, nb_threshold=0)

    cases = test_cases()
    if args.pocket and os.path.exists(args.pocket):
        sym2z = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17, "As": 33, "Se": 34, "Br": 35, "I": 53}
        lines = open(args.pocket).read().splitlines()
        n = int(lines[0])
        zs, cs = [], []
        for ln in lines[2 : 2 + n]:
            parts = ln.split()
            if parts[0] in sym2z:
                zs.append(sym2z[parts[0]])
                cs.append([float(parts[1]), float(parts[2]), float(parts[3])])
        cases.append((f"pocket({len(zs)}a)", zs, np.array(cs, dtype=np.float32), 0.0))

    print(f"{'Molecule':16s} {'N':>4s} {'E_pt (eV)':>14s} {'|dE_cpu|':>10s} {'|dE_gpu|':>10s} {'F_max_cpu':>10s} {'F_rmse_cpu':>10s} {'|dE_g-c|':>10s} {'cpu_ms':>7s} {'gpu_ms':>7s}")
    max_de = 0.0
    max_frmse = 0.0
    with tempfile.TemporaryDirectory() as td:
        for name, zs, coords, charge in cases:
            xyz = os.path.join(td, f"{name}.xyz")
            write_xyz(xyz, zs, coords)
            pt = calc({"coord": coords, "numbers": np.array(zs, dtype=np.int64), "charge": charge}, forces=True)
            e_pt = float(pt["energy"].detach())
            f_pt = pt["forces"].detach().cpu().numpy()

            zc = run_zmlip(args.zmlip, args.weights, xyz, charge, "cpu")
            zg = run_zmlip(args.zmlip, args.weights, xyz, charge, "gpu")
            de_c = abs(zc["energy_ev"] - e_pt)
            de_g = abs(zg["energy_ev"] - e_pt)
            de_gc = abs(zg["energy_ev"] - zc["energy_ev"])
            fc = np.array(zc["forces"])
            fd_c = np.abs(fc - f_pt)
            f_max = float(fd_c.max())
            f_rmse = float(np.sqrt((fd_c ** 2).mean()))
            max_de = max(max_de, de_c, de_g)
            max_frmse = max(max_frmse, f_rmse)
            print(f"{name:16s} {len(zs):4d} {e_pt:14.6f} {de_c:10.2e} {de_g:10.2e} {f_max:10.2e} {f_rmse:10.2e} {de_gc:10.2e} {zc['elapsed_ms']:7.2f} {zg['elapsed_ms']:7.2f}")

        # Finite-difference check on water and ethanol
        print("\nFinite-difference force check (central, eps=1e-3 A):")
        eps = 1e-3
        for name, zs, coords, charge in cases[:2]:
            xyz = os.path.join(td, f"{name}_fd0.xyz")
            write_xyz(xyz, zs, coords)
            zc = run_zmlip(args.zmlip, args.weights, xyz, charge, "cpu")
            f_an = np.array(zc["forces"])
            f_fd = np.zeros_like(f_an)
            for i in range(len(zs)):
                for d in range(3):
                    cp = coords.copy()
                    cp[i, d] += eps
                    write_xyz(xyz, zs, cp)
                    ep = run_zmlip(args.zmlip, args.weights, xyz, charge, "cpu")["energy_ev"]
                    cm = coords.copy()
                    cm[i, d] -= eps
                    write_xyz(xyz, zs, cm)
                    em = run_zmlip(args.zmlip, args.weights, xyz, charge, "cpu")["energy_ev"]
                    f_fd[i, d] = -(ep - em) / (2.0 * eps)
            diff = np.abs(f_an - f_fd)
            print(f"  {name}: max |F_vjp - F_fd| = {diff.max():.2e} eV/A, RMSE = {np.sqrt((diff**2).mean()):.2e} eV/A")

    print(f"\nSummary: max |dE| = {max_de:.2e} eV, max F_rmse = {max_frmse:.2e} eV/A")


if __name__ == "__main__":
    main()
