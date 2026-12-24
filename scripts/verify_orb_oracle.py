#!/usr/bin/env python3
"""Verify pure-Zig `zmlip` (CPU and Metal GPU) against official `orb-models` PyTorch oracle.

Tests both `orb-v3-direct-omol` and `orb-v3-conservative-omol` on:
  - water (H2O, Q=0, S=1)
  - ethanol (C2H5OH, Q=0, S=1)
  - aspirin (C9H8O4, Q=0, S=1)
  - acetate (CH3COO-, Q=-1, S=1)
  - ammonium (NH4+, Q=+1, S=1)
  - methyl radical (CH3., Q=0, S=2)
  - real protein-ligand pocket slice (PXR chain B SRL ligand + nearby pocket residues)

Also performs a central finite-difference check of the conservative VJP forces (`F = -dE/dr`).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ase
import numpy as np
import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f: f  # type: ignore[attr-defined]

sys.path.insert(0, str(Path.home() / ".cache/zmlip/orb-models"))
from orb_models.forcefield import pretrained  # noqa: E402

ZMLIP_BIN = Path(__file__).resolve().parent.parent / "zig-out" / "bin" / "zmlip"
CACHE_DIR = Path.home() / ".cache/zmlip"
PXR_CIF = Path.home() / ".cache/zmlip/1ilh.cif"


def make_molecules() -> list[tuple[str, ase.Atoms]]:
    mols: list[tuple[str, ase.Atoms]] = []

    water = ase.Atoms(
        symbols="OHH",
        positions=[
            [0.000000, 0.000000, 0.117300],
            [0.000000, 0.757200, -0.469200],
            [0.000000, -0.757200, -0.469200],
        ],
    )
    water.info["charge"] = 0
    water.info["spin"] = 1
    mols.append(("water", water))

    ethanol = ase.Atoms(
        symbols="CCOHHHHHH",
        positions=[
            [-0.7510, 0.1450, 0.0000],
            [0.6540, -0.4330, 0.0000],
            [1.6130, 0.6250, 0.0000],
            [-1.4980, -0.6560, 0.0000],
            [-0.9030, 0.7660, 0.8890],
            [-0.9030, 0.7660, -0.8890],
            [0.7790, -1.0740, 0.8840],
            [0.7790, -1.0740, -0.8840],
            [2.4950, 0.2420, 0.0000],
        ],
    )
    ethanol.info["charge"] = 0
    ethanol.info["spin"] = 1
    mols.append(("ethanol", ethanol))

    # Aspirin (C9H8O4, 21 atoms, approximate 3D geometry)
    aspirin = ase.Atoms(
        symbols=["C", "C", "C", "C", "C", "C", "C", "O", "O", "O", "C", "O", "C", "H", "H", "H", "H", "H", "H", "H", "H"],
        positions=[
            [0.000, 0.000, 0.000],
            [1.390, 0.000, 0.000],
            [2.085, 1.204, 0.000],
            [1.390, 2.408, 0.000],
            [0.000, 2.408, 0.000],
            [-0.695, 1.204, 0.000],
            [-0.730, -1.290, 0.000],
            [-1.950, -1.350, 0.000],
            [0.020, -2.410, 0.000],
            [2.080, -1.200, 0.000],
            [3.200, -1.380, 0.720],
            [3.680, -0.550, 1.480],
            [3.800, -2.750, 0.500],
            [3.165, 1.204, 0.000],
            [1.930, 3.344, 0.000],
            [-0.540, 3.344, 0.000],
            [-1.775, 1.204, 0.000],
            [-0.520, -3.190, 0.000],
            [4.660, -2.850, 1.150],
            [3.080, -3.520, 0.760],
            [4.120, -2.870, -0.540],
        ],
    )
    aspirin.info["charge"] = 0
    aspirin.info["spin"] = 1
    mols.append(("aspirin", aspirin))

    acetate = ase.Atoms(
        symbols="CCOO HHH".replace(" ", ""),
        positions=[
            [-0.72, 0.00, 0.00],
            [0.80, 0.00, 0.00],
            [1.41, 1.09, 0.00],
            [1.41, -1.09, 0.00],
            [-1.10, 1.03, 0.00],
            [-1.10, -0.51, 0.89],
            [-1.10, -0.51, -0.89],
        ],
    )
    acetate.info["charge"] = -1
    acetate.info["spin"] = 1
    mols.append(("acetate(-1)", acetate))

    ammonium = ase.Atoms(
        symbols="NHHHH",
        positions=[
            [0.000, 0.000, 0.000],
            [0.589, 0.589, 0.589],
            [-0.589, -0.589, 0.589],
            [-0.589, 0.589, -0.589],
            [0.589, -0.589, -0.589],
        ],
    )
    ammonium.info["charge"] = 1
    ammonium.info["spin"] = 1
    mols.append(("ammonium(+1)", ammonium))

    methyl_rad = ase.Atoms(
        symbols="CHHH",
        positions=[
            [0.000, 0.000, 0.000],
            [1.080, 0.000, 0.000],
            [-0.540, 0.935, 0.000],
            [-0.540, -0.935, 0.000],
        ],
    )
    methyl_rad.info["charge"] = 0
    methyl_rad.info["spin"] = 2
    mols.append(("methyl_rad(S=2)", methyl_rad))

    # Extract a real protein-ligand pocket slice from PXR_all_with_ligands.cif if available
    if PXR_CIF.exists():
        lig_rows = []
        rec_rows = []
        for line in PXR_CIF.read_text().splitlines():
            if not (line.startswith("ATOM ") or line.startswith("HETATM ")):
                continue
            parts = line.split()
            if len(parts) < 13:
                continue
            alt = parts[4]
            if alt not in (".", "?", "A"):
                continue
            comp = parts[5]
            if comp in ("HOH", "WAT", "DOD", "SOL"):
                continue
            elem = parts[2].capitalize()
            x, y, z = float(parts[10]), float(parts[11]), float(parts[12])
            if comp == "SRL":
                lig_rows.append((elem, [x, y, z], parts[6], parts[8]))
            else:
                rec_rows.append((elem, [x, y, z], parts[6], parts[8]))
        if lig_rows:
            lig_pos = np.array([r[1] for r in lig_rows])
            keep_res = set()
            for _, pos, ch, seq in rec_rows:
                d2 = np.sum((lig_pos - np.array(pos)) ** 2, axis=1)
                if np.min(d2) <= 5.0**2:
                    keep_res.add((ch, seq))
            sel = [(e, p) for e, p, ch, seq in rec_rows if (ch, seq) in keep_res] + [
                (e, p) for e, p, _, _ in lig_rows
            ]
            # Keep deterministic cap if huge (>300 atoms)
            pocket = ase.Atoms(symbols=[s[0] for s in sel], positions=[s[1] for s in sel])
            pocket.info["charge"] = 0
            pocket.info["spin"] = 1
            mols.append((f"pxr_pocket({len(sel)}a)", pocket))

    return mols


def write_xyz(path: Path, atoms: ase.Atoms) -> None:
    lines = [str(len(atoms)), "oracle"]
    for sym, pos in zip(atoms.get_chemical_symbols(), atoms.positions):
        lines.append(f"{sym:<3} {pos[0]:16.8f} {pos[1]:16.8f} {pos[2]:16.8f}")
    path.write_text("\n".join(lines) + "\n")


def run_zmlip(xyz: Path, weights: Path, charge: int, spin: int, backend: str) -> dict:
    cmd = [
        str(ZMLIP_BIN),
        "eval",
        "--input",
        str(xyz),
        "--weights",
        str(weights),
        "--charge",
        str(charge),
        "--spin",
        str(spin),
        "--forces",
        "--json",
        f"--{backend}",
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def verify_model(name: str, loader_fn, ckpt: Path, sf: Path, mols: list[tuple[str, ase.Atoms]]) -> bool:
    print(f"\n### {name}")
    model, adapter = loader_fn(
        weights_path=str(ckpt),
        device="cpu",
        precision="float32-highest",
        compile=False,
    )
    print(f"Loaded PyTorch oracle (zbl_agg={model.pair_repulsion_fn.node_aggregation})")
    print(
        "| Molecule | Atoms | E_pt (eV) | |dE_int_cpu| (eV) | |dE_int_gpu| (eV) | F_max_cpu (eV/A) | F_rmse_cpu (eV/A) | |dE_gpu-cpu| (eV) | CPU ms | Metal ms |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        for mname, atoms in mols:
            xyz = Path(td) / f"{mname}.xyz"
            write_xyz(xyz, atoms)
            q = int(atoms.info["charge"])
            s = int(atoms.info["spin"])

            batch = adapter.from_ase_atoms(atoms, edge_method="knn_brute_force", device="cpu")
            out_pt = model(batch, compute_forces=True, compute_stress=False, fp64_energy=True)
            e_pt = float(out_pt["energy"].detach().cpu().numpy().reshape(-1)[0])
            e_int_pt = float(out_pt["interaction_energy"].detach().cpu().numpy().reshape(-1)[0])
            f_pt = out_pt["forces"].detach().cpu().numpy()

            z_cpu = run_zmlip(xyz, sf, q, s, "cpu")
            z_gpu = run_zmlip(xyz, sf, q, s, "gpu")

            e_int_cpu = float(z_cpu["interaction_energy_ev"])
            f_cpu = np.array(z_cpu["forces"], dtype=np.float64)
            e_int_gpu = float(z_gpu["interaction_energy_ev"])
            f_gpu = np.array(z_gpu["forces"], dtype=np.float64)

            de_cpu = abs(e_int_cpu - e_int_pt)
            de_gpu = abs(e_int_gpu - e_int_pt)
            de_gc = abs(e_int_gpu - e_int_cpu)
            df_cpu = f_cpu - f_pt
            f_max_cpu = float(np.max(np.abs(df_cpu)))
            f_rmse_cpu = float(np.sqrt(np.mean(df_cpu**2)))
            f_max_gc = float(np.max(np.abs(f_gpu - f_cpu)))

            tol_e = 5e-4
            tol_f = 5e-3 if name.startswith("Conservative") else 2e-3
            if de_cpu > tol_e or de_gpu > tol_e or f_rmse_cpu > tol_f or de_gc > 5e-4 or f_max_gc > 5e-4:
                all_ok = False

            print(
                f"| {mname} | {len(atoms)} | {e_pt:.4f} | {de_cpu:.2e} | {de_gpu:.2e} | {f_max_cpu:.2e} | {f_rmse_cpu:.2e} | {de_gc:.2e} | {z_cpu['elapsed_ms']:.2f} | {z_gpu['elapsed_ms']:.2f} |"
            )

        # Finite-difference check for conservative VJP on water & ethanol
        if name.startswith("Conservative"):
            print("\nFinite-difference VJP check (central diff, eps = 1e-3 A):")
            eps = 1e-3
            for mname, atoms in mols[:2]:
                xyz = Path(td) / f"{mname}_fd.xyz"
                write_xyz(xyz, atoms)
                q = int(atoms.info["charge"])
                s = int(atoms.info["spin"])
                z0 = run_zmlip(xyz, sf, q, s, "cpu")
                f_ana = np.array(z0["forces"], dtype=np.float64)
                f_fd = np.zeros_like(f_ana)
                pos0 = atoms.positions.copy()
                for i in range(len(atoms)):
                    for c in range(3):
                        atoms.positions = pos0.copy()
                        atoms.positions[i, c] += eps
                        write_xyz(xyz, atoms)
                        ep = float(run_zmlip(xyz, sf, q, s, "cpu")["energy_ev"])
                        atoms.positions = pos0.copy()
                        atoms.positions[i, c] -= eps
                        write_xyz(xyz, atoms)
                        em = float(run_zmlip(xyz, sf, q, s, "cpu")["energy_ev"])
                        f_fd[i, c] = -(ep - em) / (2.0 * eps)
                atoms.positions = pos0
                diff = f_ana - f_fd
                max_d = float(np.max(np.abs(diff)))
                rmse_d = float(np.sqrt(np.mean(diff**2)))
                print(f"  {mname}: max |F_vjp - F_fd| = {max_d:.2e} eV/A, RMSE = {rmse_d:.2e} eV/A")
                if rmse_d > 5e-3:
                    all_ok = False
    return all_ok


def main() -> None:
    if not ZMLIP_BIN.exists():
        raise SystemExit(f"Missing binary: {ZMLIP_BIN}")
    mols = make_molecules()
    ok1 = verify_model(
        "Direct (orb-v3-direct-omol)",
        pretrained.orb_v3_direct_omol,
        CACHE_DIR / "orb-v3-direct-omol-20250820.ckpt",
        CACHE_DIR / "orb-v3-direct-omol.safetensors",
        mols,
    )
    ok2 = verify_model(
        "Conservative (orb-v3-conservative-omol)",
        pretrained.orb_v3_conservative_omol,
        CACHE_DIR / "orb-v3-conservative-omol-20250820.ckpt",
        CACHE_DIR / "orb-v3-conservative-omol.safetensors",
        mols,
    )
    print("\nOverall oracle check:", "PASS" if (ok1 and ok2) else "FAIL")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
