#!/usr/bin/env python3
"""Export orb-v3 checkpoints (direct or conservative OMol) to SafeTensors + JSON metadata.

Usage:
    uv run --python 3.12 --with "torch>=2.8.0,<3.0.0" --with safetensors --with ase --with numpy \
        python3 scripts/export_orb_safetensors.py \
        --ckpt ~/.cache/zmlip/orb-v3-direct-omol-20250820.ckpt \
        --out ~/.cache/zmlip/orb-v3-direct-omol.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import ase.data
import numpy as np
import torch
from safetensors.torch import save_file


def infer_config(sd: dict[str, torch.Tensor], ckpt_name: str) -> dict[str, object]:
    is_conservative = "grad_forces_normalizer.bn.running_var" in sd
    has_forces_head = "heads.forces.mlp.NN-0.weight" in sd
    has_charge_spin = "model.conditioner.charge_embedding.W" in sd
    has_confidence = "heads.confidence.mlp.NN-1.weight" in sd

    latent_dim = int(sd["model.atom_emb.embeddings.weight"].shape[1])
    num_elements = int(sd["model.atom_emb.embeddings.weight"].shape[0]) - 1
    base_mlp_hidden_dim = int(sd["model._encoder._node_fn.mlp.NN-0.weight"].shape[0])
    head_mlp_hidden_dim = int(sd["heads.energy.mlp.NN-0.weight"].shape[0])

    num_layers = 0
    while f"model.gnn_stacks.{num_layers}._node_mlp.mlp.NN-0.weight" in sd:
        num_layers += 1

    base_mlp_depth = 0
    while f"model._encoder._node_fn.mlp.NN-{base_mlp_depth}.weight" in sd:
        base_mlp_depth += 1
    base_mlp_depth -= 1  # hidden layers count

    head_mlp_depth = 0
    while f"heads.energy.mlp.NN-{head_mlp_depth}.weight" in sd:
        head_mlp_depth += 1
    head_mlp_depth -= 1

    edge_in_dim = int(sd["model._encoder._edge_fn.mlp.NN-0.weight"].shape[1])
    num_bases = int(sd["model.rbf_transform.bessel_weights"].shape[0])
    ang_dim = edge_in_dim // num_bases
    lmax = int(round(math.sqrt(ang_dim))) - 1
    assert (lmax + 1) ** 2 * num_bases == edge_in_dim, (
        f"Unexpected edge_in_dim={edge_in_dim} for num_bases={num_bases}"
    )

    radius = float(sd["model.rbf_transform.r_max"].item())
    e_mean = float(sd["heads.energy.normalizer.bn.running_mean"].item())
    e_std = math.sqrt(float(sd["heads.energy.normalizer.bn.running_var"].item()))
    if has_forces_head:
        f_mean = float(sd["heads.forces.normalizer.bn.running_mean"].item())
        f_std = math.sqrt(float(sd["heads.forces.normalizer.bn.running_var"].item()))
    elif is_conservative:
        f_mean = float(sd["grad_forces_normalizer.bn.running_mean"].item())
        f_std = math.sqrt(float(sd["grad_forces_normalizer.bn.running_var"].item()))
    else:
        f_mean = 0.0
        f_std = 1.0

    # Per upstream pretrained.py:
    # - orb_v3_direct_omol uses ZBL node_aggregation="sum", compute_gradients=True
    # - orb_v3_conservative_omol uses ZBL node_aggregation="mean", compute_gradients=False
    #   (BC quirk from how the 20250820 conservative OMol checkpoint was trained).
    zbl_node_aggregation = "mean" if is_conservative else "sum"
    confidence_num_bins = (
        int(sd["heads.confidence.mlp.NN-1.weight"].shape[0]) if has_confidence else 0
    )

    return {
        "architecture": "orb-v3",
        "model_type": "conservative" if is_conservative else "direct",
        "source_checkpoint": ckpt_name,
        "latent_dim": latent_dim,
        "num_elements": num_elements,
        "num_layers": num_layers,
        "base_mlp_hidden_dim": base_mlp_hidden_dim,
        "base_mlp_depth": base_mlp_depth,
        "head_mlp_hidden_dim": head_mlp_hidden_dim,
        "head_mlp_depth": head_mlp_depth,
        "activation": "silu",
        "mlp_norm": "rms_norm",
        "rms_norm_eps": float(torch.finfo(torch.float32).eps),
        "radius": radius,
        "max_num_neighbors": 120,
        "num_bases": num_bases,
        "lmax": lmax,
        "angular_dim": ang_dim,
        "outer_product_with_cutoff": True,
        "attention_gate": "sigmoid",
        "distance_cutoff": True,
        "has_charge_spin_cond": has_charge_spin,
        "has_forces_head": has_forces_head,
        "has_confidence_head": has_confidence,
        "confidence_num_bins": confidence_num_bins,
        "force_remove_mean": True,
        "force_remove_torque_nonpbc": True,
        "zbl_enabled": True,
        "zbl_p": 6,
        "zbl_a_exp": 0.300,
        "zbl_a_prefactor": 0.4543,
        "zbl_node_aggregation": zbl_node_aggregation,
        "zbl_z_index_offset": 1,  # Matches upstream pair_repulsion.py: Z_u = argmax(one_hot(Z)) + 1
        "energy_norm_mean": e_mean,
        "energy_norm_std": e_std,
        "force_norm_mean": f_mean,
        "force_norm_std": f_std,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--meta-out", type=Path, default=None)
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = infer_config(sd, args.ckpt.name)

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if v.dtype in (torch.int64, torch.int32):
            continue  # Skip num_batches_tracked counters
        if k.startswith("model._decoder."):
            continue  # Unused decoder head in forcefield regressor
        tensors[k] = v.detach().contiguous().to(torch.float32)

    # Embed exact ASE covalent radii used by ZBLBasis.
    tensors["zbl.covalent_radii"] = torch.tensor(
        np.asarray(ase.data.covalent_radii, dtype=np.float32), dtype=torch.float32
    )

    # Also embed config scalars as string metadata inside SafeTensors header.
    meta = {k: json.dumps(v) if isinstance(v, (bool, int, float)) else str(v) for k, v in cfg.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out), metadata=meta)

    meta_path = args.meta_out or args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(cfg, indent=2) + "\n")
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Exported {len(tensors)} tensors ({size_mb:.2f} MiB) -> {args.out}")
    print(f"Metadata -> {meta_path}")
    print(f"  model_type={cfg['model_type']} layers={cfg['num_layers']} latent={cfg['latent_dim']} zbl_agg={cfg['zbl_node_aggregation']}")


if __name__ == "__main__":
    main()
