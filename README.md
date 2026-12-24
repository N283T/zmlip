# zmlip

Pure-Zig 0.17.1 Machine Learning Interatomic Potential (MLIP) engine implementing `orb-v3` (`Orb-Mol`, trained on OMol25), with dual **Apple Metal GPU** and **multi-threaded SIMD/Accelerate AMX CPU** backends, analytical reverse-mode VJP forces for conservative models, L-BFGS geometry relaxation, and protein–ligand binding energy decomposition (`zmlip bind`) via `zchem.sasa`.

## Features

- **Pure-Zig `orb-v3` (`MoleculeGNS`) engine**:
  - `orb-v3-direct-omol`: forward energy, direct `ForceHead` (net-force and non-PBC net-torque removal), optional `ConfidenceHead`, and ZBL pair repulsion (`node_aggregation="sum"`).
  - `orb-v3-conservative-omol`: scalar energy plus exact analytical reverse-mode VJP forces (`F = -∂E/∂r`) backpropagating through `EnergyHead → 5 × AttentionInteractionNetwork → Edge Encoder → Bessel RBF / lmax=3 Spherical Harmonics / Cutoff`, plus mean-aggregated ZBL repulsion matching upstream `pretrained.py`.
  - `ChargeSpinConditioner` sinusoidal conditioning for `total_charge` and `spin_multiplicity`.
  - Reference energies summed in **`f64`** to preserve sub-meV precision over `~10⁴–10⁵ eV` OMol25 offsets (avoiding the ~`9 meV` `f32` rounding error present in PyTorch's `LinearReferenceEnergy` on ~200+ atom pockets).
- **O(N) neighbor graph** (`src/graph.zig`): spatial cell-list search (`r_cut = 6.0 Å`, `max_num_neighbors = 120`, exact `f64` distance sorting) with periodic and non-periodic support.
- **Metal GPU + SIMD CPU backends** (`src/metal_backend.zig`, `src/cpu_backend.zig`): runtime Objective-C/Metal dispatch with `fastMathEnabled = false` (`gemm_tiled`, `rms_norm_fwd/bwd`, `silu_fwd/bwd`), unified-memory shared buffers on Apple Silicon, and macOS Accelerate AMX / portable SIMD fallback.
- **L-BFGS optimizer** (`src/lbfgs.zig`): limited-memory BFGS (`m = 10`, max atom displacement cap `0.2 Å`, `fmax` convergence in `eV/Å`) with optional fixed-atom mask (`--freeze-backbone`).
- **Structure I/O & binding energy pipeline** (`src/structure_io.zig`): XYZ, SDF/MOL, PDB, and mmCIF readers; XYZ/mmCIF writers; complete-residue pocket slicing; empirical Eisenberg–McLachlan SASA solvation via `zchem.sasa`.

## Build

Requires **Zig 0.17.1** and sibling repo `../zchem`.

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

## Exporting Weights

Weights are not committed to this repository. Download upstream checkpoints from `orbital-materials/orb-models` and convert them to SafeTensors + JSON metadata:

```bash
uv run --python 3.12 --with "torch>=2.8.0,<3.0.0" --with safetensors --with "ase>=3.25.0,<4" --with numpy \
    python3 scripts/export_orb_safetensors.py \
    --ckpt ~/.cache/zmlip/orb-v3-direct-omol-20250820.ckpt \
    --out ~/.cache/zmlip/orb-v3-direct-omol.safetensors

uv run --python 3.12 --with "torch>=2.8.0,<3.0.0" --with safetensors --with "ase>=3.25.0,<4" --with numpy \
    python3 scripts/export_orb_safetensors.py \
    --ckpt ~/.cache/zmlip/orb-v3-conservative-omol-20250820.ckpt \
    --out ~/.cache/zmlip/orb-v3-conservative-omol.safetensors
```

## CLI Usage

```bash
# Single-point energy & forces
zmlip eval --input mol.xyz --weights orb-v3-direct-omol.safetensors --charge 0 --spin 1 --forces [--cpu|--gpu] [--json]

# Geometry relaxation (optional frozen receptor backbone)
zmlip relax --input in.xyz --out out.xyz --weights orb-v3-conservative-omol.safetensors --fmax 0.05 --max-steps 200 [--freeze-backbone]

# Protein-ligand binding energy decomposition
zmlip bind --complex complex.cif --ligand-chain LIG --weights orb-v3-direct-omol.safetensors --pocket-radius 8.0 [--relax] [--out-json result.json]
```

## Oracle Verification (vs `orb-models` PyTorch, `float32-highest`, Apple M5 Ultra)

Interaction energy errors (`|ΔE_int|`) compare `interaction_energy` directly to isolate PyTorch's `f32` `LinearReferenceEnergy` rounding (`0.0093 eV` on the 224-atom PXR pocket vs `3.73e-09 eV` error for `zmlip`'s `f64` summation).

### Direct (`orb-v3-direct-omol`)

| Molecule | Atoms | `E_pt` (eV) | `\|ΔE_int_cpu\|` (eV) | `\|ΔE_int_gpu\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | `\|ΔE_gpu-cpu\|` (eV) | CPU ms | Metal ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 3 | -2079.8640 | 2.64e-08 | 2.64e-08 | 9.66e-07 | 4.57e-07 | 0.00e+00 | 5.05 | 5.08 |
| ethanol | 9 | -4218.4671 | 6.83e-08 | 3.62e-07 | 6.39e-06 | 1.88e-06 | 4.30e-07 | 7.84 | 13.04 |
| aspirin | 21 | -17653.1956 | 1.19e-06 | 1.19e-06 | 1.85e-05 | 6.46e-06 | 0.00e+00 | 12.85 | 19.23 |
| acetate(-1) | 7 | -6218.9335 | 1.48e-06 | 1.48e-06 | 1.44e-05 | 5.36e-06 | 0.00e+00 | 6.74 | 12.22 |
| ammonium(+1) | 5 | -1547.8716 | 1.55e-06 | 1.55e-06 | 1.41e-06 | 7.61e-07 | 0.00e+00 | 5.89 | 12.68 |
| methyl_rad(S=2) | 4 | -1083.5637 | 2.16e-07 | 2.16e-07 | 7.07e-07 | 3.56e-07 | 0.00e+00 | 6.16 | 5.34 |
| pxr_pocket(224a) | 224 | -332102.4256 | 3.89e-05 | 4.04e-06 | 1.16e-04 | 1.92e-05 | 4.30e-05 | 94.56 | 73.30 |

### Conservative (`orb-v3-conservative-omol`, analytical reverse-mode VJP)

| Molecule | Atoms | `E_pt` (eV) | `\|ΔE_int_cpu\|` (eV) | `\|ΔE_int_gpu\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | `\|ΔE_gpu-cpu\|` (eV) | CPU ms | Metal ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 3 | -2079.8639 | 9.25e-08 | 9.25e-08 | 1.00e-06 | 4.15e-07 | 0.00e+00 | 6.64 | 7.04 |
| ethanol | 9 | -4218.4682 | 3.55e-07 | 3.55e-07 | 6.37e-06 | 1.81e-06 | 0.00e+00 | 18.13 | 25.66 |
| aspirin | 21 | -17653.2069 | 3.19e-07 | 3.19e-07 | 1.58e-05 | 3.44e-06 | 0.00e+00 | 34.82 | 39.49 |
| acetate(-1) | 7 | -6218.9364 | 3.49e-07 | 6.89e-07 | 2.25e-06 | 8.35e-07 | 3.40e-07 | 13.12 | 19.63 |
| ammonium(+1) | 5 | -1547.8755 | 9.95e-07 | 9.95e-07 | 1.49e-06 | 5.62e-07 | 0.00e+00 | 10.02 | 19.48 |
| methyl_rad(S=2) | 4 | -1083.5033 | 3.84e-07 | 3.84e-07 | 1.13e-06 | 5.24e-07 | 0.00e+00 | 7.56 | 7.66 |
| pxr_pocket(224a) | 224 | -332111.4108 | 1.42e-04 | 9.86e-05 | 1.17e-04 | 2.07e-05 | 4.30e-05 | 258.29 | 216.35 |

**Finite-difference VJP check** (central differences, `ε = 1e-3 Å`):
- `water`: `max |F_vjp - F_fd| = 8.92e-05 eV/Å`, `RMSE = 5.94e-05 eV/Å`
- `ethanol`: `max |F_vjp - F_fd| = 6.65e-04 eV/Å`, `RMSE = 2.03e-04 eV/Å`

## Scientific Caveats & Limitations

- **ML-GBSA vs FEP/TI**: `ΔE_bind = E_complex - E_pocket - E_ligand_free` is a **gas-phase potential energy difference**. `ΔG_est (ML-GBSA)` adds an empirical Eisenberg–McLachlan SASA solvation term (`zchem.sasa`, heavy-atom radii) and omits conformational/vibrational entropy (`-TΔS`), explicit solvent / bridging waters, and protonation/tautomer equilibria. It is **not** a substitute for rigorous free-energy perturbation (FEP) or thermodynamic integration (TI).
- **Explicit hydrogens required**: `orb-v3-omol` was trained on all-atom OMol25 DFT geometries (`ωB97M-V/def2-TZVPD`) with explicit hydrogens. Running `zmlip bind` directly on unprotonated heavy-atom X-ray structures (e.g., raw PDB/mmCIF without hydrogen placement) produces unphysical energies and interaction magnitudes; always protonate and assign correct total charges/spin multiplicities before physical interpretation.
- **Upstream `ZBLBasis` convention**: `orb-models`'s `pair_repulsion.py` computes `Z_u = argmax(one_hot(Z)) + 1` (shifted by +1), and the `20250820` conservative OMol checkpoint was trained with `node_aggregation="mean"`. `zmlip` reproduces both conventions verbatim (`zbl_z_index_offset=1`, `zbl_node_aggregation`) for exact checkpoint parity.
- **No stress head**: `orb-v3-direct-omol` and `orb-v3-conservative-omol` molecular evaluations do not currently expose virial stress tensors.
- **Small-molecule latency**: For small molecules (`N < ~30`), Metal command-buffer submission overhead makes CPU (Accelerate AMX) slightly faster than Metal GPU; Metal outperforms CPU on larger pockets (e.g., 224 atoms).
