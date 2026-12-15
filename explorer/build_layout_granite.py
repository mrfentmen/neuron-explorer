"""Seriated sheet layouts for Granite 4.1 3B, in the explorer's layout_<kind>.npz format.

Same idea as build_layout.py (place neurons so similar down-projection columns sit together), but it reads
the local safetensors snapshot instead of downloading, and it does not assume intermediate_size is a perfect
square. map3d.js uses gridSide = ceil(sqrt(N)) — 96 for Qwen's 9216, 91 for Granite's 8192 — so cells are
row * 91 + col and the last row is short.

    uv run python explorer/build_layout_granite.py --method pca     # seconds
    uv run python explorer/build_layout_granite.py --method umap    # ~15 min, better placement

Writes explorer/cache/layout_writes.npz and backs up the Qwen one next to it on first run.
"""
import argparse
import json
import math
import os
import shutil

import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ibm-granite/granite-4.1-3b")
ap.add_argument("--kind", default="writes", choices=["writes", "reads"])
ap.add_argument("--method", default="pca", choices=["pca", "umap"])
ap.add_argument("--pca", type=int, default=50)
ap.add_argument("--neighbors", type=int, default=30)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "layout_writes.npz"))
a = ap.parse_args()

# local_files_only: never reach for the network. Granite is already in the HF cache.
root = snapshot_download(a.model, allow_patterns=["*.safetensors", "*.json"], local_files_only=True)
index = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
raw = json.load(open(os.path.join(root, "config.json")))
cfg = raw.get("text_config", raw)  # multimodal configs wrap it; Granite's is flat
L, N = cfg["num_hidden_layers"], cfg["intermediate_size"]
side = math.ceil(math.sqrt(N))
print(f"{a.model}: {L} layers x {N} neurons, grid {side}x{side} ({side * side - N} unused cells)")


def tensor(name):
    with safe_open(os.path.join(root, index[name]), "pt") as f:
        return f.get_tensor(name).float().numpy()


if a.method == "umap":
    import umap

cells = np.zeros((L, N), np.int16)
for l in range(L):
    pre = f"model.layers.{l}.mlp."
    if a.kind == "writes":
        X = tensor(pre + "down_proj.weight").T  # [N, hidden] — the direction the neuron writes
    else:
        X = np.concatenate([tensor(pre + "gate_proj.weight"), tensor(pre + "up_proj.weight")], 1)  # [N, 2*hidden]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    X -= X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    Z = U[:, : a.pca] * S[: a.pca]
    if a.method == "umap":
        xy = umap.UMAP(n_neighbors=a.neighbors, min_dist=0.05, metric="cosine",
                       random_state=0).fit_transform(Z)
    else:
        xy = Z[:, :2]  # first two principal components: a linear seriation

    by_y = np.argsort(xy[:, 1], kind="stable")
    for r in range(side):
        band = by_y[r * side:(r + 1) * side]
        if not len(band):
            break
        band = band[np.argsort(xy[band, 0], kind="stable")]
        cells[l, band] = r * side + np.arange(len(band))
    print(f"L{l} done ({side} rows, last row {len(by_y) - (side - 1) * side} neurons)", flush=True)

assert cells.max() < side * side, "cell index outside the grid"
assert (cells.reshape(L, -1) >= 0).all()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
backup = os.path.join(os.path.dirname(a.out), "layout_writes.qwen.npz")
if os.path.exists(a.out) and not os.path.exists(backup):
    shutil.copy2(a.out, backup)
    print("backed up the existing layout ->", backup)
np.savez(a.out, cell=cells)
print("->", a.out, cells.shape, f"{os.path.getsize(a.out) / 1e3:.0f} KB")
