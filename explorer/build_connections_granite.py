"""Direct-path connections for Granite 4.1 3B, in the explorer's connections_<model>.npz format.

Same maths as build_connections.py (P[B, A] = (W_gate_j[B] . v_A) * (W_up_j[B] . v_A) with
v_A = (1 + w_j) * W_down_i[:, A], |P| z-scored per column / per row, top k per neuron and side), but it reads the
flat Granite config and the `model.layers.N.` weight prefix instead of Qwen's `model.language_model.layers.N.`.

    uv run python explorer/build_connections_granite.py --max-layer 3   # smoke: time the first pairs
    uv run python explorer/build_connections_granite.py                 # full run, ~40 layers

Writes explorer/cache/connections_<model>.npz: {down,up}_layer [L, N, k] int8, {down,up}_n int16,
{down,up}_z float16, {down,up}_sign int8, plus k.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ibm-granite/granite-4.1-3b")
ap.add_argument("--k", type=int, default=24)
ap.add_argument("--max-layer", type=int, default=0, help="smoke test: only fill layers below this (0 = all)")
ap.add_argument("--out", default=None)
a = ap.parse_args()

root = snapshot_download(a.model, allow_patterns=["*.safetensors", "*.json"], local_files_only=True)
index = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
raw = json.load(open(os.path.join(root, "config.json")))
cfg = raw.get("text_config", raw)  # Granite's config is flat; keep the wrapper case for other checkpoints
L, N, K = cfg["num_hidden_layers"], cfg["intermediate_size"], a.k
out_path = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache",
                                 f"connections_{a.model.split('/')[-1].replace('.', '_')}.npz")
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32 if dev == "cpu" else torch.bfloat16
prefix = "model.layers.{}." if "model.layers.0.mlp.down_proj.weight" in index else "model.language_model.layers.{}."
print(f"{a.model}: {L} layers x {N} neurons, k={K}, device {dev}; prefix {prefix}", flush=True)


def tensor(name):
    with safe_open(os.path.join(root, index[name]), "pt") as f:
        return f.get_tensor(name).to(dev, dtype)


# down columns of layer i are reused by every later layer, so they are loaded once and kept (1.7 GB for Granite);
# gate/up/norm of layer j are only needed inside that j's loop and are freed after it, which keeps the peak low
_down = {}


def down_of(i):
    if i not in _down:
        _down[i] = tensor(prefix.format(i) + "mlp.down_proj.weight")
    return _down[i]

best = {s: (torch.full((L, N, K), -1e9, device=dev), torch.zeros((L, N, K), dtype=torch.int16, device=dev),
            torch.zeros((L, N, K), dtype=torch.int16, device=dev), torch.zeros((L, N, K), dtype=torch.int8, device=dev))
        for s in ("down", "up")}


def merge(side, l, z, idx, other_layer, sign):
    bz, bl, bn, bs = best[side]
    cz = torch.cat([bz[l], z], 1)
    cl = torch.cat([bl[l], torch.full_like(idx, other_layer, dtype=torch.int16)], 1)
    cn = torch.cat([bn[l], idx.to(torch.int16)], 1)
    cs = torch.cat([bs[l], sign], 1)
    top = cz.topk(K, dim=1)
    bz[l], bl[l], bn[l], bs[l] = top.values, cl.gather(1, top.indices), cn.gather(1, top.indices), cs.gather(1, top.indices)


t0 = time.time()
pairs = 0
with torch.inference_mode():
    for j in range(1, L):
        if a.max_layer and j >= a.max_layer:
            break
        gate_j = tensor(prefix.format(j) + "mlp.gate_proj.weight")
        up_j = tensor(prefix.format(j) + "mlp.up_proj.weight")
        norm_j = (1.0 + tensor(prefix.format(j) + "post_attention_layernorm.weight").float()).to(dtype)
        for i in range(j):
            V = down_of(i) * norm_j[:, None]  # [hidden, N_i]
            P = (gate_j @ V).float() * (up_j @ V).float()  # [N_j (B), N_i (A)]
            M = P.abs()
            # downstream of A (layer i): column A over B
            zc = (M - M.mean(0, keepdim=True)) / (M.std(0, keepdim=True) + 1e-8)
            top = zc.topk(K, dim=0)  # [K, N_i]
            sgn = torch.where(P.gather(0, top.indices) > 0, 1, -1).to(torch.int8)
            merge("down", i, top.values.T, top.indices.T, j, sgn.T)
            # upstream of B (layer j): row B over A
            zr = (M - M.mean(1, keepdim=True)) / (M.std(1, keepdim=True) + 1e-8)
            top = zr.topk(K, dim=1)  # [N_j, K]
            sgn = torch.where(P.gather(1, top.indices) > 0, 1, -1).to(torch.int8)
            merge("up", j, top.values, top.indices, i, sgn)
            del P, M, zc, zr
            pairs += 1
        del gate_j, up_j, norm_j
        print(f"L{j} done ({pairs} pairs, {time.time() - t0:.0f}s)", flush=True)

out = {}
for side, (bz, bl, bn, bs) in best.items():
    out[f"{side}_z"] = bz.clamp(min=-60000).cpu().numpy().astype(np.float16)
    out[f"{side}_layer"] = bl.cpu().numpy().astype(np.int8)
    out[f"{side}_n"] = bn.cpu().numpy()
    out[f"{side}_sign"] = bs.cpu().numpy()
os.makedirs(os.path.dirname(out_path), exist_ok=True)
np.savez_compressed(out_path, **out, k=K)
print("->", out_path, f"{os.path.getsize(out_path) / 1e6:.0f} MB", f"in {time.time() - t0:.0f}s")
