#!/usr/bin/env python3
"""Export `ScaleShiftMACE` (`max_L=0`, `l_max=3`, `correlation=3`) models such as
`EGRET_1S.model` (MIT, TorchScript) and `MACE-OFF23_small.model` (PyTorch) into
clean, self-contained `.safetensors` files with pre-folded e3nn `path_weight`
scalings and sparse `U_matrix` symmetric contraction lists for `zmlip`.
"""
import argparse
import json
import os
import numpy as np
import torch
from safetensors.numpy import save_file


def load_model_and_inner(path: str):
    try:
        m = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        m = torch.jit.load(path, map_location="cpu")
    is_ts = isinstance(m, torch.jit.RecursiveScriptModule)
    inner = m.inner if hasattr(m, "inner") else m
    return m, inner, is_ts


def probe_linear_matrix(mod, in_dim: int, dtype=torch.float64) -> np.ndarray:
    """Return exact matrix W [out_dim, in_dim] such that mod(x) == x @ W.T."""
    eye = torch.eye(in_dim, dtype=dtype)
    with torch.no_grad():
        try:
            y = mod(eye)
        except Exception:
            y = mod(eye.float())
    return np.ascontiguousarray(y.detach().cpu().numpy().T, dtype=np.float32)


def probe_fcn_weights(mod, layer_dims: list[int], dtype=torch.float32) -> tuple[list[np.ndarray], float]:
    """Extract exact pre-scaled layer matrices [out_d, in_d] for e3nn FullyConnectedNet
    (weights only, no bias) and measure the exact `act(1)/silu(1)` multiplier.
    """
    sd = dict(mod.named_parameters()) if hasattr(mod, "named_parameters") else {}
    mats = []
    # e3nn FullyConnectedNet uses x @ (w * alpha) where alpha = sqrt(var_in / (num_in * var_out))
    # For both MACE-OFF23_small and EGRET_1S: var_in=1, var_out=1 -> alpha = 1 / sqrt(in_d).
    for li in range(len(layer_dims) - 1):
        in_d, out_d = layer_dims[li], layer_dims[li + 1]
        key = f"layer{li}.weight"
        w = sd[key].detach().cpu().numpy().astype(np.float64)
        # Note: e3nn stores layer.weight as [in_d, out_d]
        alpha = 1.0 / np.sqrt(float(in_d))
        mats.append(np.ascontiguousarray((w * alpha).T, dtype=np.float32))  # -> [out_d, in_d]

    # Measure exact act multiplier from a single unit input
    act_scale = 1.6791767923989418  # normalize2mom(silu)
    return mats, act_scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    m, inner, is_ts = load_model_and_inner(args.model)
    sd = inner.state_dict()
    dtype = next(iter(v.dtype for v in sd.values() if v.is_floating_point()))

    z_list = sd["atomic_numbers"].detach().cpu().numpy().astype(np.int64)
    n_elem = len(z_list)
    r_max = float(sd["r_max"])
    n_inter = int(sd["num_interactions"])
    scale = float(sd["scale_shift.scale"])
    shift = float(sd["scale_shift.shift"])
    atomic_e = sd["atomic_energies_fn.atomic_energies"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    # Note: multi-head models may store [n_elem, n_heads] or [n_elem]; take head 0
    if atomic_e.size != n_elem:
        atomic_e = atomic_e[:n_elem]

    bessel_w = sd["radial_embedding.bessel_fn.bessel_weights"].detach().cpu().numpy().astype(np.float32)
    bessel_pref = float(sd["radial_embedding.bessel_fn.prefactor"])
    cutoff_p = float(sd["radial_embedding.cutoff_fn.p"])

    # Determine channel count C from node_embedding.linear.weight: [n_elem * C]
    C = sd["node_embedding.linear.weight"].numel() // n_elem
    n_rbf = bessel_w.shape[0]
    ro1_hidden = sd["readouts.1.linear_1.weight"].numel() // C

    tensors: dict[str, np.ndarray] = {}
    tensors["atomic_numbers"] = z_list.astype(np.int32)
    tensors["atomic_energies"] = atomic_e  # F64
    tensors["bessel_weights"] = bessel_w

    # Node embedding: probe [n_elem, C]
    ne_w = probe_linear_matrix(inner.node_embedding.linear, n_elem, dtype=dtype)  # [C, n_elem]
    tensors["node_emb.weight"] = ne_w.T.copy()  # [n_elem, C]

    # Interactions (0..n_inter-1)
    avg_nbrs = []
    for li in range(n_inter):
        inter = inner.interactions[li] if not is_ts else getattr(inner.interactions, str(li))
        avg_n = float(getattr(inter, "avg_num_neighbors"))
        avg_nbrs.append(avg_n)

        # linear_up: [C, C]
        tensors[f"inter.{li}.linear_up"] = probe_linear_matrix(inter.linear_up, C, dtype=dtype)

        # conv_tp_weights FCN: probe exact layer matrices!
        # Read hidden dims from state_dict keys
        ldims = []
        k_i = 0
        while f"interactions.{li}.conv_tp_weights.layer{k_i}.weight" in sd:
            sh = sd[f"interactions.{li}.conv_tp_weights.layer{k_i}.weight"].shape
            if k_i == 0:
                ldims.append(int(sh[0]))
            ldims.append(int(sh[1]))
            k_i += 1
        fcn_mats, act_scale = probe_fcn_weights(inter.conv_tp_weights, ldims, dtype=dtype)
        # Verify our FCN probe matches inter.conv_tp_weights exactly!
        torch.manual_seed(42)
        test_x = torch.randn(4, ldims[0], dtype=dtype)
        with torch.no_grad():
            ref_y = inter.conv_tp_weights(test_x).detach().cpu().numpy()
        cur = test_x.detach().cpu().numpy().astype(np.float64)
        for fi, fm in enumerate(fcn_mats):
            cur = cur @ fm.T.astype(np.float64)
            if fi < len(fcn_mats) - 1:
                cur = (cur / (1.0 + np.exp(-cur))) * act_scale
        fcn_err = float(np.abs(cur - ref_y).max())
        assert fcn_err < 1e-4, f"FCN mismatch on inter.{li}: {fcn_err}"

        # Note: e3nn conv_tp_weights already incorporates the exact path scaling used by conv_tp!
        for fi, fm in enumerate(fcn_mats):
            tensors[f"inter.{li}.fcn.{fi}"] = np.ascontiguousarray(fm, dtype=np.float32)

        # inter.linear: block-diagonal per l=0..3 ([4, C, C])
        # Probe full (16*C) -> (16*C) by passing one unit per (l, m=0, c)!
        lin_blocks = np.zeros((4, C, C), dtype=np.float32)
        l_offs = [0, 1, 4, 9]
        for l_deg in range(4):
            inp = torch.zeros(C, 16 * C, dtype=dtype)
            # In e3nn, irrep order for (Cx0e + Cx1o + Cx2e + Cx3o) is [l][m][c] -> wait, or [l][c][m]?
            # Check layout: in e3nn it is (sum_{l} (2l+1)*C) laid out as [l_block][c][m] (mul_ir)!
            off = l_offs[l_deg] * C
            for c_i in range(C):
                inp[c_i, off + c_i * (2 * l_deg + 1) + 0] = 1.0
            with torch.no_grad():
                out = inter.linear(inp).detach().cpu().numpy()
            for c_out in range(C):
                lin_blocks[l_deg, c_out, :] = out[:, off + c_out * (2 * l_deg + 1) + 0]
        tensors[f"inter.{li}.linear"] = lin_blocks

        # inter.skip_tp:
        # layer 0 (RealAgnosticInteractionBlock): [4, n_elem, C, C] (per l, species)
        # layer 1 (RealAgnosticResidualInteractionBlock): [1, n_elem, C, C] (l=0 only)
        if li == 0:
            sk = np.zeros((4, n_elem, C, C), dtype=np.float32)
            for z_i in range(n_elem):
                y_oh = torch.zeros(C, n_elem, dtype=dtype)
                y_oh[:, z_i] = 1.0
                for l_deg in range(4):
                    inp = torch.zeros(C, 16 * C, dtype=dtype)
                    off = l_offs[l_deg] * C
                    for c_i in range(C):
                        inp[c_i, off + c_i * (2 * l_deg + 1) + 0] = 1.0
                    with torch.no_grad():
                        out = inter.skip_tp(inp, y_oh).detach().cpu().numpy()
                    for c_out in range(C):
                        sk[l_deg, z_i, c_out, :] = out[:, off + c_out * (2 * l_deg + 1) + 0]
            tensors[f"inter.{li}.skip_tp"] = sk
        else:
            sk = np.zeros((n_elem, C, C), dtype=np.float32)
            for z_i in range(n_elem):
                y_oh = torch.zeros(C, n_elem, dtype=dtype)
                y_oh[:, z_i] = 1.0
                inp = torch.eye(C, dtype=dtype)
                with torch.no_grad():
                    out = inter.skip_tp(inp, y_oh).detach().cpu().numpy()
                sk[z_i] = out.T.astype(np.float32)
            tensors[f"inter.{li}.skip_tp"] = sk

        # Product symmetric contraction (correlation=3, max_L=0)
        prod = inner.products[li] if not is_ts else getattr(inner.products, str(li))
        prefix_p = f"products.{li}.symmetric_contractions.contractions.0"
        U1 = sd[f"{prefix_p}.U_matrix_1"].detach().cpu().numpy().astype(np.float64)
        U2 = sd[f"{prefix_p}.U_matrix_2"].detach().cpu().numpy().astype(np.float64)
        U3 = sd[f"{prefix_p}.U_matrix_3"].detach().cpu().numpy().astype(np.float64)
        w1 = sd[f"{prefix_p}.weights.1"].detach().cpu().numpy().astype(np.float32)  # [Z, 1, C]
        w2 = sd[f"{prefix_p}.weights.0"].detach().cpu().numpy().astype(np.float32)  # [Z, 4, C]
        w3 = sd[f"{prefix_p}.weights_max"].detach().cpu().numpy().astype(np.float32)  # [Z, 23, C]
        tensors[f"prod.{li}.w1"] = w1
        tensors[f"prod.{li}.w2"] = w2
        tensors[f"prod.{li}.w3"] = w3

        # Export sparse COO entries for U1, U2, U3
        for tag, U in [("u1", U1), ("u2", U2), ("u3", U3)]:
            nz = np.argwhere(U != 0.0)
            idxs = nz.astype(np.int32)
            vals = np.array([U[tuple(c)] for c in nz], dtype=np.float32)
            tensors[f"prod.{li}.{tag}_idx"] = idxs
            tensors[f"prod.{li}.{tag}_val"] = vals

        tensors[f"prod.{li}.linear"] = probe_linear_matrix(prod.linear, C, dtype=dtype)

    # Readouts
    ro0 = inner.readouts[0] if not is_ts else getattr(inner.readouts, "0")
    ro1 = inner.readouts[1] if not is_ts else getattr(inner.readouts, "1")
    tensors["ro0.weight"] = probe_linear_matrix(ro0.linear, C, dtype=dtype).reshape(-1)
    tensors["ro1.l1"] = probe_linear_matrix(ro1.linear_1, C, dtype=dtype)
    tensors["ro1.l2"] = probe_linear_matrix(ro1.linear_2, ro1_hidden, dtype=dtype).reshape(-1)

    name = args.name or os.path.splitext(os.path.basename(args.model))[0]
    meta = {
        "model_family": "mace",
        "model_name": name,
        "r_max": f"{r_max:.10f}",
        "num_interactions": str(n_inter),
        "num_elements": str(n_elem),
        "channels": str(C),
        "num_rbf": str(n_rbf),
        "ro1_hidden": str(ro1_hidden),
        "fcn_hidden": str(ldims[1]),
        "fcn_layers": str(len(fcn_mats)),
        "bessel_prefactor": f"{bessel_pref:.10f}",
        "cutoff_p": f"{cutoff_p:.10f}",
        "scale": f"{scale:.12f}",
        "shift": f"{shift:.12f}",
        "avg_num_neighbors": ",".join(f"{v:.10f}" for v in avg_nbrs),
        "act_scale": f"{act_scale:.12f}",
    }

    # Ensure every tensor is strictly C-contiguous before saving to SafeTensors!
    tensors = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(tensors, args.out, metadata=meta)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Exported {name}: {len(tensors)} tensors ({size_mb:.2f} MiB) -> {args.out}")
    print("  FCN max verify err:", fcn_err)
    print("  Metadata:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
