#!/usr/bin/env python3
"""Export an `isayevlab/aimnet2-wb97m-d3` safetensors member + DFT-D3BJ tables
and architecture metadata into a self-contained `.safetensors` file for `zmlip`.
"""
import argparse
import json
import os
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from aimnet.calculators import AIMNet2Calculator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="isayevlab/aimnet2-wb97m-d3")
    ap.add_argument("--member", default="ensemble_0.safetensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Load official calculator to obtain exact D3BJ parameter tables and metadata.
    calc = AIMNet2Calculator(args.repo, nb_threshold=0)
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(args.repo, "config.json")
    w_path = hf_hub_download(args.repo, args.member)
    with open(cfg_path) as f:
        cfg = json.load(f)

    tensors: dict[str, np.ndarray] = {}
    with safe_open(w_path, framework="np") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    # Bundle exact DFT-D3BJ tables from nvalchemiops via AIMNet2Calculator.
    d3 = calc.external_dftd3
    tensors["d3.c6ab"] = d3.c6ab.detach().cpu().numpy().astype(np.float32)
    tensors["d3.cn_ref"] = d3.cn_ref.detach().cpu().numpy().astype(np.float32)
    tensors["d3.r4r2"] = d3.r4r2.detach().cpu().numpy().astype(np.float32)
    tensors["d3.rcov"] = d3.rcov.detach().cpu().numpy().astype(np.float32)

    # Determine MLP layer counts per pass and energy head.
    pass_idx = 0
    pass_depths = []
    while f"mlps.{pass_idx}.0.weight" in tensors:
        li = 0
        while f"mlps.{pass_idx}.{li * 2}.weight" in tensors:
            li += 1
        pass_depths.append(str(li))
        pass_idx += 1

    e_layers = 0
    while f"outputs.energy_mlp.mlp.{e_layers * 2}.weight" in tensors:
        e_layers += 1

    meta = {
        "model_family": "aimnet2",
        "family_name": str(cfg.get("family_name", args.repo)),
        "member": args.member,
        "cutoff": str(cfg.get("cutoff", 5.0)),
        "nfeature": "16",
        "nshifts_s": str(tensors["aev.shifts_s"].shape[0]),
        "ncomb_v": str(tensors["conv_a.agh"].shape[2]),
        "d2features": "true",
        "num_passes": str(len(pass_depths)),
        "pass_depths": ",".join(pass_depths),
        "energy_mlp_layers": str(e_layers),
        "coulomb_sr_rc": str(cfg.get("coulomb_sr_rc", 4.6)),
        "coulomb_sr_envelope": str(cfg.get("coulomb_sr_envelope", "exp")),
        "has_d3": "true" if cfg.get("needs_dispersion", False) else "false",
        "d3_s6": str(d3.s6),
        "d3_s8": str(d3.s8),
        "d3_a1": str(d3.a1),
        "d3_a2": str(d3.a2),
        "d3_smoothing_on": str(d3.smoothing_on),
        "d3_smoothing_off": str(d3.smoothing_off),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(tensors, args.out, metadata=meta)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Exported {len(tensors)} tensors ({size_mb:.2f} MiB) -> {args.out}")
    print("Metadata:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
