# zmlip

Pure-Zig 0.17.1 Machine Learning Interatomic Potential (MLIP) engine supporting **three model families / five open-weight biomolecular potentials** — auto-detected from SafeTensors metadata — with persistent GPU-resident **Apple Metal** acceleration, multi-threaded **SIMD/Accelerate AMX CPU** execution, analytical reverse-mode VJP forces, **automated receptor/ligand protonation (`--protonate`)** via `zhyd` + `zchem`, L-BFGS geometry relaxation, and protein–ligand binding energy decomposition (`zmlip bind`) via `zchem.sasa`.

## Supported Models

| Family | Model | Source / License | Elements | Charge/Spin | Forces | Backend |
|---|---|---|---|---|---|---|
| `orb-v3` | `orb-v3-direct-omol` | `orbital-materials/orb-models` (ungated) | 83 (OMol25) | Q + S | Direct `ForceHead` + ZBL (`sum`) | Metal GPU + CPU |
| `orb-v3` | `orb-v3-conservative-omol` | `orbital-materials/orb-models` (ungated) | 83 (OMol25) | Q + S | Analytical VJP + ZBL (`mean`) | Metal GPU + CPU |
| `aimnet2` | `aimnet2-wb97m-d3` (member 0) | `isayevlab/aimnet2-wb97m-d3` (MIT, ungated) | 14 (H,B,C,N,O,F,Si,P,S,Cl,As,Se,Br,I) | Q + NSE partial charges | Analytical VJP + SR/LR Coulomb + DFT-D3(BJ) | Metal GPU + CPU |
| `mace` | `egret-1s` | `rowansci/egret-public` (MIT, ungated) | 10 (H,C,N,O,F,P,S,Cl,Br,I) | Neutral | Analytical VJP (`ScaleShiftMACE`, `max_L=0`) | CPU (SIMD/AMX) |
| `mace` | `mace-off23-small` | `ACEsuit/mace-off` (ungated) | 10 (H,C,N,O,F,P,S,Cl,Br,I) | Neutral | Analytical VJP (`ScaleShiftMACE`, `max_L=0`) | CPU (SIMD/AMX) |

### Candidate Survey Notes (Why Some Models Were Skipped)
- **`facebook/OMol25` (`eSEN-OMol25`)** and **`facebook/UMA` (`UMA-S`/`UMA-M`)**: **manually gated** on Hugging Face under the **FAIR Chemistry License v1** (verified via HF Hub API: `"gated": "manual"`). Not bundled or automated to avoid gating/license barriers.
- **`isayevlab/aimnet2-b973c`**: returns HTTP `401 Unauthorized` on HF Hub API.
- **`MACE-OFF24_medium` / `EGRET_1M` (`max_L=1`)**: ungated and promising next additions; require `l=1` equivariant symmetric contractions / Clebsch-Gordan tensor products (future work).

## Architecture Highlights

- **Single-command-buffer Metal GPU backend (`src/metal_backend.zig`, `src/orb.zig`)**:
  - Model weights remain **GPU-resident** across calls (uploaded once at model load).
  - Persistent grow-only **`ScratchBuf` pools** eliminate per-layer `MTLBuffer` allocation/release churn.
  - Deterministic, zero-atomic **CSR gather kernels** (`orb_csr_scatter_agg`, `orb_bwd_node_accum`) plus fused `orb_attn_gates`, `orb_edge_concat3`, `orb_node_concat3`, `orb_bwd_e_upd`, `orb_bwd_edge_accum`, `orb_mean_pool`, `rms_norm_fwd/bwd`, `silu_fwd/bwd`, `gelu_fwd/bwd`, and tiled IEEE-FP32 `gemm_tiled` (`fastMathEnabled = false`).
  - Entire `orb-v3` forward pass (encoders + all 5 interaction layers + mean pool + direct force head) executes in **1 `MTLCommandBuffer`**; conservative backward executes in **1 additional `MTLCommandBuffer`**.
- **AIMNet2 (`src/aimnet2.zig`)**: exact AEV (`rc_s = 5.0 Å`, 16 shifted Gaussians + cosine cutoff), `ConvSV` scalar+vector convolutions, 3-pass GELU MLP with **Neural Charge Equilibration (NSE)**, `f64` `atomic_shift`, short-range Coulomb subtraction (`rc = 4.6 Å`, exponential mollifier) + full pairwise Coulomb addition, **DFT-D3(BJ)** dispersion with analytical coordination-number gradient forces, and full analytical reverse-mode VJP.
- **MACE / Egret-1S (`src/mace.zig`)**: exact `e3nn` `component`-normalized `y`-polar `l ≤ 3` spherical harmonics + analytical gradients, Bessel radial basis + `p = 5` polynomial cutoff, `normalize2mom(SiLU)` FCN radial weights, sparse COO `U_matrix_{1,2,3}` symmetric contractions (`1 + 16 + 353 = 370` nonzeros), `f64` `atomic_energies` summation, and analytical reverse-mode VJP.
- **Automated Protonation (`src/protonate.zig`, `--protonate`)**:
  - Spawns `zhyd run --ph <pH> --strip-h --state-json` (auto-detected via `--zhyd`, `../zhyd/zig-out/bin/zhyd`, relative to executable, or `PATH`) for receptor mmCIF/PDB structures and propagates per-residue formal charges from `zhyd.protonation.v1` JSON.
  - Uses `zchem.hydrogens.addHsWithCoords` in-process for SDF/MOL ligands (preserving inferred formal charges).
  - Scans for overlapping `H-H` clashes (`< 0.3 Å`) and warns clearly on stderr when multi-alt-conf crystallographic disorder produces duplicate hydrogens.
- **Structure I/O, Relaxation & Binding (`src/structure_io.zig`, `src/lbfgs.zig`, `src/model.zig`)**: XYZ, SDF/MOL, PDB, mmCIF readers; XYZ/mmCIF writers; `--ligand-chain` and separate `--ligand-sdf` complex support; L-BFGS (`m = 10`, `--freeze-backbone`); Eisenberg–McLachlan SASA solvation via `zchem.sasa`.

## Build

Requires **Zig 0.17.1** and sibling repo `../zchem` (plus optional `../zhyd/zig-out/bin/zhyd` at runtime for `--protonate` on PDB/mmCIF).

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

## Exporting Weights

Weights are cached under `~/.cache/zmlip/` and are never committed to this repository.

```bash
# 1. Orb-v3 (Direct & Conservative)
uv run --python 3.12 --with "torch>=2.8.0,<3.0.0" --with safetensors --with "ase>=3.25.0,<4" --with numpy \
    python3 scripts/export_orb_safetensors.py \
    --ckpt ~/.cache/zmlip/orb-v3-direct-omol-20250820.ckpt \
    --out ~/.cache/zmlip/orb-v3-direct-omol.safetensors

uv run --python 3.12 --with "torch>=2.8.0,<3.0.0" --with safetensors --with "ase>=3.25.0,<4" --with numpy \
    python3 scripts/export_orb_safetensors.py \
    --ckpt ~/.cache/zmlip/orb-v3-conservative-omol-20250820.ckpt \
    --out ~/.cache/zmlip/orb-v3-conservative-omol.safetensors

# 2. AIMNet2 (isayevlab/aimnet2-wb97m-d3, bundles exact DFT-D3BJ tables)
uv run --python 3.12 --with "aimnet[hf]" --with safetensors --with numpy --with "torch>=2.5" \
    python3 scripts/export_aimnet2_safetensors.py \
    --out ~/.cache/zmlip/aimnet2_wb97m_d3_0.safetensors

# 3. Egret-1S (MIT) & MACE-OFF23-small
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 uv run --python 3.12 \
    --with "torch>=2.6,<2.10" --with mace-torch --with e3nn --with safetensors --with numpy \
    python3 scripts/export_mace_safetensors.py \
    --model ~/.cache/zmlip/mace/EGRET_1S.model \
    --out ~/.cache/zmlip/egret_1s.safetensors --name egret-1s

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 uv run --python 3.12 \
    --with "torch>=2.6,<2.10" --with mace-torch --with e3nn --with safetensors --with numpy \
    python3 scripts/export_mace_safetensors.py \
    --model ~/.cache/zmlip/mace/MACE-OFF23_small.model \
    --out ~/.cache/zmlip/mace_off23_small.safetensors --name mace-off23-small
```

## CLI Usage

```bash
# Single-point energy & forces (auto-detects orb / aimnet2 / mace)
zmlip eval --input mol.xyz --weights ~/.cache/zmlip/aimnet2_wb97m_d3_0.safetensors --charge 0 --forces [--cpu|--gpu] [--json]

# Geometry relaxation (optional protonation & frozen receptor backbone)
zmlip relax --input in.cif --out out.cif --weights ~/.cache/zmlip/orb-v3-conservative-omol.safetensors --protonate --fmax 0.05 --max-steps 200 [--freeze-backbone]

# Protein-ligand binding energy (mmCIF/PDB with --ligand-chain OR separate PDB + --ligand-sdf)
zmlip bind --complex 1HVY_D16_protein.pdb --ligand-sdf 1HVY_D16_ligand_start_conf.sdf \
    --weights ~/.cache/zmlip/orb-v3-conservative-omol.safetensors \
    --pocket-radius 6.0 --protonate --ph 7.4 [--zhyd PATH] [--relax] [--out-json result.json] [--cpu|--gpu]
```

## Metal GPU Optimization: Before vs After (Apple M5 Ultra, 64 GPU cores)

Pocket slices extracted from `1ilh.cif`: **224 atoms** (`r = 5.0 Å`) and **556 atoms** (`r = 8.0 Å`), full energy + forces (`--forces`).

| Model | Pocket | Edges | CPU ms | Old Metal ms | **New Metal ms** | vs Old Metal | vs CPU | `\|ΔE_gpu-cpu\|` (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `orb-v3-direct` | 224a | 5,258 | 85.27 | 60.75 | **37.79** | **1.61×** | **2.26×** | `4.30e-05` |
| `orb-v3-direct` | 556a | 18,572 | 241.37 | 170.89 | **90.22** | **1.89×** | **2.68×** | `1.07e-04`* |
| `orb-v3-conservative` | 224a | 5,258 | 235.56 | 188.85 | **57.82** | **3.27×** | **4.07×** | `0.00e+00` |
| `orb-v3-conservative` | 556a | 18,572 | 777.12 | 630.22 | **186.47** | **3.38×** | **4.17×** | `0.00e+00` |
| `aimnet2-wb97m-d3` | 224a | 3,354 | 28.24 | — | **17.35** | — | **1.63×** | `1.58e-05` |
| `aimnet2-wb97m-d3` | 556a | 11,306 | 63.34 | — | **40.57** | — | **1.56×** | `1.58e-05` |
| `egret-1s` | 224a / 556a | 2,334 / 8,300 | 97.53 / 248.92 | — | — (CPU) | — | — | — |
| `mace-off23-small` | 224a / 556a | 2,334 / 8,300 | 96.70 / 250.08 | — | — (CPU) | — | — | — |

*\*`1.07e-04 eV` on `E_int = +1074.10 eV` (relative error `1.0e-7`, 1 float32 ULP in `e_raw * std * N`).*

## Oracle Verification (Apple M5 Ultra)

### 1. `orb-v3-direct-omol` (vs `orb-models` PyTorch, `float32-highest`)

| Molecule | N | `E_pt` (eV) | `\|ΔE_int_cpu\|` (eV) | `\|ΔE_int_gpu\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | `\|ΔE_gpu-cpu\|` | CPU ms | Metal ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 3 | -2079.8640 | 2.64e-08 | 2.64e-08 | 9.66e-07 | 4.57e-07 | 0.00e+00 | 3.00 | 2.97 |
| ethanol | 9 | -4218.4671 | 6.83e-08 | 3.62e-07 | 6.39e-06 | 1.88e-06 | 4.30e-07 | 5.86 | 12.72 |
| aspirin | 21 | -17653.1956 | 1.19e-06 | 1.70e-06 | 1.85e-05 | 6.46e-06 | 5.10e-07 | 10.79 | 13.19 |
| acetate(-1) | 7 | -6218.9335 | 1.48e-06 | 1.48e-06 | 1.44e-05 | 5.36e-06 | 0.00e+00 | 4.81 | 9.11 |
| ammonium(+1) | 5 | -1547.8716 | 1.55e-06 | 1.55e-06 | 1.41e-06 | 7.61e-07 | 0.00e+00 | 3.78 | 9.81 |
| methyl_rad(S=2) | 4 | -1083.5637 | 2.16e-07 | 2.16e-07 | 7.07e-07 | 3.56e-07 | 0.00e+00 | 3.14 | 3.27 |
| pxr_pocket(224a) | 224 | -332102.4256 | 3.89e-05 | 4.04e-06 | 1.16e-04 | 1.92e-05 | 4.30e-05 | 79.32 | 39.05 |

### 2. `orb-v3-conservative-omol` (analytical VJP vs `orb-models` PyTorch)

| Molecule | N | `E_pt` (eV) | `\|ΔE_int_cpu\|` (eV) | `\|ΔE_int_gpu\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | `\|ΔE_gpu-cpu\|` | CPU ms | Metal ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 3 | -2079.8639 | 9.25e-08 | 9.25e-08 | 1.00e-06 | 4.15e-07 | 0.00e+00 | 4.62 | 4.63 |
| ethanol | 9 | -4218.4682 | 3.55e-07 | 3.55e-07 | 6.37e-06 | 1.81e-06 | 0.00e+00 | 11.70 | 16.46 |
| aspirin | 21 | -17653.2069 | 3.19e-07 | 3.19e-07 | 1.55e-05 | 3.49e-06 | 0.00e+00 | 25.19 | 14.21 |
| acetate(-1) | 7 | -6218.9364 | 3.49e-07 | 6.89e-07 | 2.25e-06 | 8.35e-07 | 3.40e-07 | 8.91 | 14.49 |
| ammonium(+1) | 5 | -1547.8755 | 9.95e-07 | 9.95e-07 | 1.49e-06 | 5.62e-07 | 0.00e+00 | 7.38 | 15.17 |
| methyl_rad(S=2) | 4 | -1083.5033 | 3.84e-07 | 3.84e-07 | 1.13e-06 | 5.24e-07 | 0.00e+00 | 5.43 | 5.30 |
| pxr_pocket(224a) | 224 | -332111.4108 | 1.42e-04 | 1.42e-04 | 1.14e-04 | 2.04e-05 | 0.00e+00 | 238.66 | 65.71 |

Central FD VJP check (`ε = 1e-3 Å`): water `max=8.92e-05, RMSE=5.94e-05 eV/Å`; ethanol `max=6.65e-04, RMSE=2.03e-04 eV/Å`.

### 3. `aimnet2-wb97m-d3` (vs `AIMNet2Calculator`, member 0, incl. NSE + Coulomb + DFT-D3BJ)

| Molecule | N | `E_pt` (eV) | `\|ΔE_cpu\|` (eV) | `\|ΔE_gpu\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | `\|ΔE_gpu-cpu\|` | CPU ms | Metal ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 3 | -2081.046108 | 8.71e-07 | 8.71e-07 | 3.42e-07 | 2.23e-07 | 0.00e+00 | 1.01 | 0.81 |
| ethanol | 9 | -4221.436703 | 3.89e-07 | 3.89e-07 | 2.33e-06 | 7.96e-07 | 0.00e+00 | 1.09 | 1.24 |
| acetate(-1) | 7 | -6222.498459 | 1.17e-06 | 1.17e-06 | 2.79e-06 | 9.96e-07 | 0.00e+00 | 0.95 | 0.98 |
| ammonium(+1) | 5 | -1549.212655 | 2.10e-07 | 2.10e-07 | 1.42e-06 | 1.09e-06 | 0.00e+00 | 0.75 | 0.87 |
| cysteine_zwit | 14 | -19651.416873 | 9.03e-07 | 9.03e-07 | 4.20e-06 | 1.35e-06 | 0.00e+00 | 1.65 | 1.69 |
| aspirin | 21 | -17663.419291 | 5.07e-06 | 5.07e-06* | 1.05e-05 | 2.23e-06 | 0.00e+00* | 2.34 | 2.34* |
| pocket(224a) | 224 | -332265.563676 | 5.16e-05 | 6.73e-05 | 2.58e-05 | 6.10e-06 | 1.58e-05 | 26.64 | 20.64 |

*\*With `rows >= 64` GPU dispatch threshold (`aspirin` stays on CPU AMX to avoid small-batch CB overhead).*
Central FD VJP check (`ε = 1e-3 Å`): water `max=1.13e-03, RMSE=4.37e-04 eV/Å`; ethanol `max=3.78e-03, RMSE=1.41e-03 eV/Å`.

### 4. `egret-1s` (MIT, vs TorchScript `EGRET_1S.model` `float32`)

| Molecule | N | `E_pt` (eV) | `\|ΔE_tot\|` (eV) | `\|ΔE_int\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| water | 3 | -2081.124512 | 8.93e-05 | 3.72e-07 | 8.06e-07 | 3.46e-07 | 1.28 |
| ethanol | 9 | -4221.443359 | 1.34e-03 | 1.56e-06 | 2.15e-06 | 9.76e-07 | 4.19 |
| aspirin | 21 | -17663.507812 | 3.31e-03 | 5.79e-06 | 8.83e-06 | 1.99e-06 | 9.39 |
| chlorobenzene | 12 | -18832.287109 | 2.14e-03 | 7.31e-06 | 4.56e-06 | 1.10e-06 | 5.70 |
| cysteine | 14 | -19651.519531 | 1.91e-03 | 1.88e-06 | 5.63e-06 | 1.63e-06 | 6.46 |
| pocket(224a) | 224 | -332287.125000 | 3.11e-01† | 1.57e-04 | 3.87e-05 | 6.10e-06 | 97.53 |

*†`EGRET_1S.model` stores and sums `atomic_energies` in `float32`, introducing `0.31 eV` rounding error at `-332,287 eV`; `zmlip` sums `atomic_energies` in `f64`, and `|ΔE_int|` is `1.57e-04 eV`.*
Central FD VJP check (`ε = 1e-3 Å`): water `max=2.51e-04, RMSE=1.18e-04 eV/Å`; ethanol `max=1.71e-03, RMSE=8.86e-04 eV/Å`.

### 5. `mace-off23-small` (vs PyTorch `MACE-OFF23_small.model` `float64`)

| Molecule | N | `E_pt` (eV) | `\|ΔE_tot\|` (eV) | `F_max_cpu` (eV/Å) | `F_rmse_cpu` (eV/Å) | CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| water | 3 | -2081.120937 | 1.10e-07 | 8.53e-07 | 4.43e-07 | 1.28 |
| ethanol | 9 | -4221.448454 | 1.66e-06 | 1.45e-06 | 5.60e-07 | 4.25 |
| aspirin | 21 | -17663.491227 | 5.50e-07 | 2.84e-06 | 9.96e-07 | 9.54 |
| chlorobenzene | 12 | -18832.287939 | 3.16e-06 | 2.24e-06 | 1.02e-06 | 5.46 |
| cysteine | 14 | -19651.625220 | 3.55e-06 | 3.59e-06 | 1.30e-06 | 6.18 |
| pocket(224a) | 224 | -332298.251454 | 6.40e-05 | 2.08e-05 | 4.38e-06 | 96.70 |

Central FD VJP check (`ε = 1e-3 Å`): water `max=4.13e-04, RMSE=2.19e-04 eV/Å`; ethanol `max=2.28e-03, RMSE=7.29e-04 eV/Å`.

## Protonation Benchmark (`zmlip bind`, Before vs After `--protonate`)

### `1ILH` (`SRL`, `r = 8.0 Å`, `orb-v3-direct-omol`, Metal GPU)

| Mode | Atoms (complex / pocket / lig) | Formal Q (c / p / l) | `ΔE_int` (kcal/mol) | `ΔG_solv` (kcal/mol) | `ΔG_est` (kcal/mol) |
|---|---|---|---:|---:|---:|
| Unprotonated | 556 / 523 / 33 | 0 / 0 / 0 | -131.60 | -12.59 | -144.19 |
| `--protonate` (`zhyd` pH 7.4) | 1,442 / 1,351 / 91 | -3 / -3 / 0 | -172.35 | -12.65 | -185.00 |

### `1HVY_D16` (PDB + `--ligand-sdf`, `r = 6.0 Å`, 0 H-H clashes)

| Model | Mode | Atoms (c / p / l) | Formal Q (c / p / l) | `ΔE_int` (kcal/mol) | `ΔG_solv` (kcal/mol) | `ΔG_est` (kcal/mol) |
|---|---|---|---|---:|---:|---:|
| `orb-v3-direct` | Unprotonated | 290 / 258 / 32 | 0 / 0 / 0 | -26.44 | -7.99 | -34.42 |
| `orb-v3-direct` | `--protonate` (`zhyd` + `zchem` pH 7.4) | 776 / 722 / 54 | 0 / 0 / 0 | -56.66 | -8.04 | -64.71 |
| `orb-v3-conservative` | `--protonate` (`zhyd` + `zchem` pH 7.4) | 776 / 722 / 54 | 0 / 0 / 0 | -44.05 | -8.04 | -52.09 |
| `mace-off23-small` | `--protonate` (`zhyd` + `zchem` pH 7.4) | 776 / 722 / 54 | 0 / 0 / 0 | -31.91 | -8.04 | -39.95 |
| `egret-1s` | `--protonate` (`zhyd` + `zchem` pH 7.4) | 776 / 722 / 54 | 0 / 0 / 0 | -29.38 | -8.04 | -37.42 |
| `aimnet2-wb97m-d3` | `--protonate` (`zhyd` + `zchem` pH 7.4) | 776 / 722 / 54 | 0 / 0 / 0 | +1.48 | -8.04 | -6.56 |

## Scientific Caveats & Limitations

- **ML-GBSA vs FEP/TI**: `ΔE_bind = E_complex - E_pocket - E_ligand_free` is a **gas-phase potential energy difference**. `ΔG_est (ML-GBSA)` adds an empirical Eisenberg–McLachlan SASA solvation term (`zchem.sasa`, heavy-atom radii) and omits conformational/vibrational entropy (`-TΔS`), explicit solvent/bridging waters, and protonation/tautomer equilibria. It is **not** a substitute for rigorous free-energy perturbation (FEP) or thermodynamic integration (TI).
- **Multi-alt-conf ligand disorder in `1ILH`/`SRL`**: `SRL` in `1ilh.cif` has 3-way crystallographic disorder (alt confs `A`/`B`/`C`). In the current `zhyd` build, placing H atoms on all conformers yields 23 overlapping `H-H` pairs at `0.000 Å` inside `SRL` alt `A`. Potentials without ZBL short-range damping (e.g., `mace-off23-small`, `egret-1s`) blow up on `0.000 Å` clashes. `zmlip` detects and warns about `< 0.3 Å` `H-H` clashes automatically; filter or supply a clean single-conformer `--ligand-sdf` for disordered ligands.
- **Ligand protonation / pKa shifts (`1HVY_D16`)**: `zchem.hydrogens.addHsWithCoords` preserves the formal charges encoded in the input SDF. `1HVY_D16_ligand_start_conf.sdf` represents raltitrexed (`D16`) with protonated neutral `-COOH` groups (`Q_l = 0`), whereas at physiological pH 7.4 both carboxylates are expected to be deprotonated (`Q_l = -2`). Users should supply properly protonated/tautomerized SDF ligands and pass `--charge-*` overrides when pKa shifts occur in the pocket.
- **Unrelaxed single-point sensitivity**: On `1HVY_D16` (unrelaxed start-conf crystal pose), `aimnet2-wb97m-d3` reports `ΔE_int = +1.48 kcal/mol` vs `-29` to `-57 kcal/mol` for `egret-1s`/`mace-off23-small`/`orb-v3`; single-point energies on unrelaxed placed hydrogens are sensitive to short steric contacts (use `--relax` with `--freeze-backbone` for physically meaningful comparison).
- **Upstream `ZBLBasis` convention**: `orb-models`'s `pair_repulsion.py` computes `Z_u = argmax(one_hot(Z)) + 1`, and the `20250820` conservative checkpoint uses `node_aggregation="mean"`. `zmlip` matches both verbatim for checkpoint parity.
- **Backend coverage**: `orb-v3` and `aimnet2` run on both Apple Metal GPU and SIMD/AMX CPU; `mace` (`egret-1s`, `mace-off23-small`) currently runs on SIMD/AMX CPU only.
- **Small-molecule latency**: For small molecules (`N < ~30–64`), Metal command-buffer launch overhead exceeds compute time, so `zmlip` automatically keeps small inputs on Accelerate AMX CPU.
