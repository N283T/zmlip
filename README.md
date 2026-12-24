# zmlip

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595750.svg)](https://doi.org/10.5281/zenodo.25595750)

Pure-Zig 0.17.1 Machine Learning Interatomic Potential (MLIP) engine supporting **three model families / five open-weight biomolecular potentials** — auto-detected from SafeTensors metadata — with persistent GPU-resident **Apple Metal** acceleration across **all 5 models**, multi-threaded **SIMD/Accelerate AMX CPU** execution, analytical reverse-mode VJP forces, **pure-Zig NVE/NVT Molecular Dynamics (`zmlip md`)**, **automated pH-aware protonation & terminal H-capping (`--protonate`)** via `zhyd` + `zchem`, L-BFGS geometry relaxation, and protein–ligand binding energy decomposition (`zmlip bind`) via `zchem.sasa`.

## Supported Models

| Family | Model | Source / License | Elements | Charge/Spin | Forces | Backend |
|---|---|---|---|---|---|---|
| `orb-v3` | `orb-v3-direct-omol` | `orbital-materials/orb-models` (ungated) | 83 (OMol25) | Q + S | Direct `ForceHead` + ZBL (`sum`) | Metal GPU + CPU |
| `orb-v3` | `orb-v3-conservative-omol` | `orbital-materials/orb-models` (ungated) | 83 (OMol25) | Q + S | Analytical VJP + ZBL (`mean`) | Metal GPU + CPU |
| `aimnet2` | `aimnet2-wb97m-d3` (member 0) | `isayevlab/aimnet2-wb97m-d3` (MIT, ungated) | 14 (H,B,C,N,O,F,Si,P,S,Cl,As,Se,Br,I) | Q + NSE partial charges | Analytical VJP + SR/LR Coulomb + DFT-D3(BJ) | Metal GPU + CPU |
| `mace` | `egret-1s` | `rowansci/egret-public` (MIT, ungated) | 10 (H,C,N,O,F,P,S,Cl,Br,I) | Neutral | Analytical VJP (`ScaleShiftMACE`, `max_L=0`) | Metal GPU + CPU |
| `mace` | `mace-off23-small` | `ACEsuit/mace-off` (ungated) | 10 (H,C,N,O,F,P,S,Cl,Br,I) | Neutral | Analytical VJP (`ScaleShiftMACE`, `max_L=0`) | Metal GPU + CPU |

### Candidate Survey Notes (Why Some Models Were Skipped)
- **`facebook/OMol25` (`eSEN-OMol25`)** and **`facebook/UMA` (`UMA-S`/`UMA-M`)**: **manually gated** on Hugging Face under the **FAIR Chemistry License v1** (`"gated": "manual"`). Not bundled or automated to avoid gating/license barriers.
- **`isayevlab/aimnet2-b973c`**: returns HTTP `401 Unauthorized` on HF Hub API.
- **`MACE-OFF24_medium` / `EGRET_1M` (`max_L=1`)**: ungated and promising next additions; require `l=1` equivariant symmetric contractions / Clebsch-Gordan tensor products (future work).

## Architecture Highlights

- **Persistent Metal GPU backend (`src/metal_backend.zig`, `src/orb.zig`, `src/mace.zig`, `src/aimnet2.zig`)**:
  - Model weights remain **GPU-resident** across calls (uploaded once at model load).
  - Persistent grow-only **`ScratchBuf` pools** eliminate per-layer `MTLBuffer` allocation/release churn.
  - Deterministic, zero-atomic **CSR gather kernels** (`orb_csr_scatter_agg`, `orb_bwd_node_accum`, `mace_msg_fwd`, `mace_msg_bwd_node`) plus fused `orb_attn_gates`, `orb_edge_concat3`, `orb_node_concat3`, `orb_bwd_e_upd`, `orb_bwd_edge_accum`, `orb_mean_pool`, `mace_linear_skip_fwd/bwd`, `mace_sym_contract_fwd/bwd`, `mace_msg_bwd_edge`, `rms_norm_fwd/bwd`, `silu_fwd/bwd`, `silu_scaled_fwd/bwd`, `gelu_fwd/bwd`, and tiled IEEE-FP32 `gemm_tiled` (`fastMathEnabled = false`).
  - `orb-v3` forward runs in **1 `MTLCommandBuffer`** (conservative backward in 1 additional CB); `mace`/`egret-1s` executes each layer's entire forward/backward (including sparse `U_matrix` symmetric contraction & CSR message passing) in **1 CB per layer**.
- **Pure-Zig Molecular Dynamics (`src/md.zig`, `zmlip md`)**:
  - **NVE** (symplectic Velocity-Verlet) and **NVT** (BAOAB Langevin thermostat, Leimkuhler & Matthews 2013) in `f64` coordinates/velocities using `zchem.element.get(Z).mass`.
  - Maxwell–Boltzmann velocity initialization, COM momentum removal, `--freeze-backbone`, multi-frame `.xyz` trajectory output, and energy-drift / temperature reporting.
- **Automated Protonation & Terminal H-Capping (`src/protonate.zig`, `src/structure_io.zig`)**:
  - Spawns `zhyd run --ph <pH> --strip-h --state-json` (auto-detected via `--zhyd`, `../zhyd/zig-out/bin/zhyd`, exe-relative, or `PATH`) for receptor mmCIF/PDB structures and propagates per-residue formal charges from `zhyd.protonation.v1` JSON.
  - Applies pH-dependent ligand ionization directly on 3D SDF/MOL structures via `zchem.protonation.Model.findSites` (preserving heavy-atom coordinates) before placing explicit H atoms via `zchem.hydrogens.addHsWithCoords`.
  - Automatically places neutral `HCAP` hydrogens on severed N (`1.01 Å` along `N -> prev.C`) and C (`1.09 Å` along `C -> next.N`) peptide bonds when slicing a pocket sphere (default on with `--protonate`; toggle via `--cap-termini` / `--no-cap-termini`).
  - Detects and warns on overlapping `H-H` pairs (`< 0.3 Å`) caused by multi-alt-conf crystallographic disorder.
- **AIMNet2 (`src/aimnet2.zig`)**: exact AEV (`rc_s = 5.0 Å`), `ConvSV`, 3-pass GELU MLP with **Neural Charge Equilibration (NSE)**, `f64` `atomic_shift`, short-range Coulomb subtraction (`rc = 4.6 Å`, exp mollifier) + full pairwise Coulomb, **DFT-D3(BJ)** with analytical coordination-number gradient forces, and analytical reverse-mode VJP.
- **MACE / Egret-1S (`src/mace.zig`)**: exact `e3nn` `component`-normalized `y`-polar `l ≤ 3` spherical harmonics + gradients, Bessel RBF + `p = 5` cutoff, `normalize2mom(SiLU)` FCN, sparse COO `U_matrix_{1,2,3}` symmetric contractions (`1 + 16 + 353 = 370` nonzeros), `f64` `atomic_energies`, and analytical reverse-mode VJP.

## Build

Requires **Zig 0.17.1** (`build.zig.zon` fetches the pinned public [`N283T/zchem`](https://github.com/N283T/zchem) dependency automatically; optional `zhyd` on `PATH` for `--protonate` on PDB/mmCIF). **Platform focus:** GPU acceleration and kernel tuning currently prioritize **macOS / Apple Silicon (Metal)**; the CPU backend runs cross-platform.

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

## Oracle Re-run Commands (Pinned `uv` Dependencies)

```bash
# Orb-v3 (Direct & Conservative)
uv run --python 3.12 \
    --with "torch>=2.8.0,<3.0.0" --with safetensors --with "ase>=3.25.0,<4" --with numpy \
    --with cached-path --with omegaconf --with dm-tree --with einops --with scipy \
    --with nvalchemi-toolkit-ops --with pydantic --with pyyaml --with tqdm --with dm-env \
    python3 scripts/verify_orb_oracle.py

# AIMNet2
uv run --python 3.12 --with "aimnet[hf]" --with safetensors --with numpy --with "torch>=2.5" \
    python3 scripts/verify_aimnet2_oracle.py \
    --zmlip ./zig-out/bin/zmlip --weights ~/.cache/zmlip/aimnet2_wb97m_d3_0.safetensors

# Egret-1S & MACE-OFF23-small
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 uv run --python 3.12 \
    --with "torch>=2.6,<2.10" --with mace-torch --with e3nn --with numpy \
    python3 scripts/verify_mace_oracle.py \
    --zmlip ./zig-out/bin/zmlip --model ~/.cache/zmlip/mace/EGRET_1S.model \
    --weights ~/.cache/zmlip/egret_1s.safetensors

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 uv run --python 3.12 \
    --with "torch>=2.6,<2.10" --with mace-torch --with e3nn --with numpy \
    python3 scripts/verify_mace_oracle.py \
    --zmlip ./zig-out/bin/zmlip --model ~/.cache/zmlip/mace/MACE-OFF23_small.model \
    --weights ~/.cache/zmlip/mace_off23_small.safetensors
```

## CLI Usage

```bash
# Single-point energy & forces (auto-detects orb / aimnet2 / mace)
zmlip eval --input mol.sdf --weights ~/.cache/zmlip/aimnet2_wb97m_d3_0.safetensors --protonate --ph 7.4 --forces [--cpu|--gpu] [--json]

# Geometry relaxation
zmlip relax --input in.cif --out out.cif --weights ~/.cache/zmlip/orb-v3-conservative-omol.safetensors --protonate --fmax 0.05 --max-steps 200 [--freeze-backbone]

# Protein-ligand binding energy (mmCIF/PDB --ligand-chain OR separate PDB + --ligand-sdf)
zmlip bind --complex 1HVY_D16_protein.pdb --ligand-sdf 1HVY_D16_ligand_start_conf.sdf \
    --weights ~/.cache/zmlip/orb-v3-conservative-omol.safetensors \
    --pocket-radius 6.0 --protonate --ph 7.4 [--cap-termini|--no-cap-termini] \
    [--ligand-charge Q] [--relax] [--out-json result.json] [--cpu|--gpu]

# Molecular Dynamics (NVE Velocity-Verlet / NVT BAOAB Langevin)
zmlip md --input ethanol.xyz --weights ~/.cache/zmlip/aimnet2_wb97m_d3_0.safetensors \
    --ensemble nve --dt 0.5 --steps 200 --temp 300 --traj eth.xyz [--cpu|--gpu] [--json]

zmlip md --complex 1HVY_D16_protein.pdb --ligand-sdf 1HVY_D16_ligand_start_conf.sdf \
    --pocket-radius 5.0 --protonate --ph 7.4 --weights ~/.cache/zmlip/egret_1s.safetensors \
    --ensemble nvt --dt 0.5 --steps 100 --temp 300 --freeze-backbone --traj pocket_nvt.xyz --gpu
```

## Metal GPU Optimization: Before vs After (Apple M5 Ultra, 64 GPU cores)

Pocket slices extracted from `1ilh.cif`: **224 atoms** (`r = 5.0 Å`) and **556 atoms** (`r = 8.0 Å`), full energy + forces (`--forces`).

| Model | Pocket | Edges | CPU ms | Old Metal ms | **New Metal ms** | vs Old Metal | vs CPU | `\|ΔE_g-c\|` (eV) | `F_rmse_g-c` (eV/Å) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orb-v3-direct` | 224a | 5,258 | 85.27 | 60.75 | **37.79** | **1.61×** | **2.26×** | `4.30e-05` | — |
| `orb-v3-direct` | 556a | 18,572 | 241.37 | 170.89 | **90.22** | **1.89×** | **2.68×** | `1.07e-04`* | — |
| `orb-v3-conservative` | 224a | 5,258 | 235.56 | 188.85 | **57.82** | **3.27×** | **4.07×** | `0.00e+00` | — |
| `orb-v3-conservative` | 556a | 18,572 | 777.12 | 630.22 | **186.47** | **3.38×** | **4.17×** | `0.00e+00` | — |
| `aimnet2-wb97m-d3` | 224a | 3,354 | 28.24 | — | **17.35** | — | **1.63×** | `1.58e-05` | — |
| `aimnet2-wb97m-d3` | 556a | 11,306 | 63.34 | — | **40.57** | — | **1.56×** | `1.58e-05` | — |
| `egret-1s` (MIT) | 224a | 2,506 | 102.27 | — | **21.38** | — | **4.78×** | `2.09e-05` | `2.03e-06` |
| `egret-1s` (MIT) | 556a | 8,300 | 255.69 | — | **34.48** | — | **7.42×** | `1.46e-05` | `1.97e-06` |
| `mace-off23-small` | 224a | 2,506 | 98.18 | — | **16.14** | — | **6.08×** | `6.53e-06` | `1.50e-06` |
| `mace-off23-small` | 556a | 8,300 | 258.90 | — | **35.72** | — | **7.25×** | `1.68e-05` | `1.59e-06` |

*\*`1.07e-04 eV` on `E_int = +1074.10 eV` (relative error `1.0e-7`, 1 float32 ULP in `e_raw * std * N`).*

## Molecular Dynamics Energy Conservation (`zmlip md`)

### 200-step NVE (`100.0 fs`, `dt = 0.500 fs`, relaxed ethanol, 9 atoms, target `< 1e-3 eV/atom`)

| Model | `E_tot` initial → final (eV) | `max \|ΔE\|/atom` (eV/atom) | `<T>` (K) | Total ms | ms/step |
|---|---|---:|---:|---:|---:|
| `orb-v3-conservative` | -4218.038028 → -4218.037304 | **`1.944e-4`** | 225.12 | 2093.4 | 10.47 |
| `aimnet2-wb97m-d3` | -4221.154230 → -4221.152923 | **`1.961e-4`** | 231.64 | **187.5** | **0.94** |
| `egret-1s` (MIT) | -4221.162507 → -4221.161838 | **`1.956e-4`** | 236.34 | 840.5 | 4.20 |
| `mace-off23-small` | -4221.168209 → -4221.167559 | **`1.936e-4`** | 229.44 | 818.7 | 4.09 |

### NVT Pocket + Ligand Smoke Test (`1HVY_D16`, `r = 5.0 Å`, 596 atoms incl. H-caps, `Q = -2`, `T = 300 K`, `--freeze-backbone`, Metal GPU)

| Model | Steps (`dt = 0.5 fs`) | `<T>` (K) | Total ms | ms/step |
|---|---:|---:|---:|---:|
| `aimnet2-wb97m-d3` | 20 (10 fs) | 229.78 | 885.5 | 44.28 |
| `egret-1s` (MIT) | 10 (5 fs) | 245.60 | 299.7 | **29.97** |

## Oracle Verification Summary (Apple M5 Ultra)

- **`orb-v3-direct-omol`** (vs `orb-models` PyTorch, `float32-highest`, incl. `224a` pocket): max `|ΔE_int_cpu| = 3.89e-05 eV`, max `|ΔE_int_gpu| = 4.04e-06 eV`, `F_rmse = 1.92e-05 eV/Å`, `|ΔE_g-c| ≤ 4.30e-05 eV`.
- **`orb-v3-conservative-omol`** (analytical VJP vs `orb-models` PyTorch): max `|ΔE_int_cpu| = |ΔE_int_gpu| = 1.42e-04 eV`, `F_rmse = 2.04e-05 eV/Å`, `|ΔE_g-c| = 0.00e+00` on 224a & 556a. FD check (`ε = 1e-3 Å`): water `RMSE = 5.94e-05`, ethanol `2.03e-04 eV/Å`.
- **`aimnet2-wb97m-d3`** (vs `AIMNet2Calculator`, member 0, incl. NSE + Coulomb + DFT-D3BJ): max `|ΔE_cpu| = 5.16e-05 eV`, max `|ΔE_gpu| = 6.73e-05 eV`, `F_rmse = 6.10e-06 eV/Å`, `|ΔE_g-c| ≤ 1.58e-05 eV`. FD check: water `RMSE = 4.37e-04`, ethanol `1.41e-03 eV/Å`.
- **`egret-1s`** (MIT, vs TorchScript `EGRET_1S.model` `float32`): max `|ΔE_int| = 1.57e-04 eV`, `F_rmse = 6.10e-06 eV/Å` (upstream `f32` `atomic_energies` gives `0.311 eV` total offset on 224a vs `zmlip` `f64`). FD check: water `RMSE = 1.18e-04`, ethanol `8.86e-04 eV/Å`.
- **`mace-off23-small`** (vs PyTorch `MACE-OFF23_small.model` `float64`): max `|ΔE_tot| = 6.40e-05 eV`, `F_rmse = 4.38e-06 eV/Å`. FD check: water `RMSE = 2.19e-04`, ethanol `7.29e-04 eV/Å`.

## Protonation & Terminal H-Capping Benchmark (`zmlip bind`, Before vs After)

### `1HVY_D16` (PDB + `--ligand-sdf`, `r = 6.0 Å`, 0 H-H clashes)

| Model | Mode | Atoms (c / p / l / caps) | Formal Q (c / p / l) | `ΔE_int` (kcal/mol) | `ΔG_solv` (kcal/mol) | `ΔG_est` (kcal/mol) |
|---|---|---|---|---:|---:|---:|
| `orb-v3-direct` | Unprotonated | 290 / 258 / 32 / 0 | 0 / 0 / 0 | -26.44 | -7.99 | -34.42 |
| `orb-v3-conservative` | `--protonate --ph 7.4 --no-cap-termini` | 773 / 722 / 51 / 0 | -3 / 0 / -3 | -229.52 | -8.04 | -237.57 |
| `orb-v3-conservative` | `--protonate --ph 7.4 --cap-termini` | 812 / 761 / 51 / **39** | -3 / 0 / -3 | **-122.85** | -8.04 | **-130.89** |
| `aimnet2-wb97m-d3` | `--protonate --ph 7.4 --cap-termini` | 812 / 761 / 51 / **39** | -3 / 0 / -3 | **-47.45** | -8.04 | **-55.50** |

### `1ILH` (`SRL`, `r = 8.0 Å`, `orb-v3-direct-omol`, Metal GPU)

| Mode | Atoms (c / p / l / caps) | Formal Q (c / p / l) | `ΔE_int` (kcal/mol) | `ΔG_solv` (kcal/mol) | `ΔG_est` (kcal/mol) |
|---|---|---|---:|---:|---:|
| Unprotonated | 556 / 523 / 33 / 0 | 0 / 0 / 0 | -131.60 | -12.59 | -144.19 |
| `--protonate --ph 7.4 --no-cap-termini` | 1,442 / 1,351 / 91 / 0 | -3 / -3 / 0 | -172.36 | -12.65 | -185.00 |
| `--protonate --ph 7.4 --cap-termini` | 1,484 / 1,393 / 91 / **42** | -3 / -3 / 0 | **-45.45** | -12.65 | **-58.09** |

## Scientific Caveats & Limitations

- **ML-GBSA vs FEP/TI**: `ΔE_bind = E_complex - E_pocket - E_ligand_free` is a **gas-phase potential energy difference**. `ΔG_est (ML-GBSA)` adds an empirical Eisenberg–McLachlan SASA solvation term (`zchem.sasa`, heavy-atom radii) and omits conformational/vibrational entropy (`-TΔS`), explicit solvent/bridging waters, and protonation/tautomer equilibria. It is **not** a substitute for rigorous free-energy perturbation (FEP) or thermodynamic integration (TI).
- **Terminal H-capping impact**: Leaving severed peptide bonds uncapped when cutting out a sphere introduces ~`100–130 kcal/mol` of spurious gas-phase radical interaction (`1ILH`: `-172.36 → -45.45 kcal/mol`; `1HVY_D16`: `-229.52 → -122.85 kcal/mol`). `--cap-termini` (on by default with `--protonate`) neutralizes severed N/C bonds with `H` caps; note that full ACE/NME capping + local relaxation is even more physically realistic than single-H capping.
- **Ligand pKa / ionization (`1HVY_D16`)**: At `--ph 7.4`, `zchem.protonation.Model.findSites` deprotonates both `-COOH` groups **and** the quinazolinone lactam NH of raltitrexed (`D16`), giving `Q_l = -3` (matching `zchem protonate --min-ph 7.4 --max-ph 7.4 --precision 0.0`). Because active-site pKa shifts can stabilize the `-2` dianion, pass `--ligand-charge -2` to evaluate alternative microstates explicitly.
- **Multi-alt-conf ligand disorder in `1ILH`/`SRL`**: `SRL` in `1ilh.cif` has 3-way crystallographic disorder (`A`/`B`/`C`), causing the current `zhyd` build to emit overlapping `H-H` pairs (`0.000 Å`). Potentials without ZBL damping (`mace-off23-small`, `egret-1s`) blow up on `0.000 Å` clashes. `zmlip` detects and warns about `< 0.3 Å` `H-H` clashes automatically; supply a clean single-conformer `--ligand-sdf` for disordered ligands.
- **Upstream `ZBLBasis` convention**: `orb-models`'s `pair_repulsion.py` computes `Z_u = argmax(one_hot(Z)) + 1`, and the `20250820` conservative checkpoint uses `node_aggregation="mean"`. `zmlip` matches both verbatim.
- **Small-molecule latency**: For small inputs (`N < ~30–64`), Metal command-buffer launch overhead exceeds compute time, so `zmlip` automatically uses Accelerate AMX CPU.
