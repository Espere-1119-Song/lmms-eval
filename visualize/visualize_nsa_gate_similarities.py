"""
Visualize NSA inter-head gate similarities from a checkpoint.

For each transformer layer, this script loads the gating projection weights
(`model.layers.{L}.self_attn.g_proj_2.weight`), splits them into 3 gates
([cmp, slc, swa]) across heads, computes pairwise cosine similarities between
heads for each gate, and saves a heatmap per layer with one subplot per gate.

Usage:
  python visualize/visualize_nsa_gate_similarities.py \
      --ckpt_dir ckpt/mixnsa/checkpoint-9800 \
      --out_dir nsa_results/gate_sims/mixnsa_9800 \
      [--dpi 180]

Notes:
- Expects HuggingFace safetensors shards with an index file
  `model.safetensors.index.json` in `--ckpt_dir`.
- Requires `safetensors`, `torch`, `matplotlib`, and optionally `seaborn`.
- Gate mapping follows lmms_eval/models/qwen25_vl/modeling_qwen2_5_vl.py:
  g_proj_2 outputs shape [num_heads*3]; gates order is [cmp, slc, swa].
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

import matplotlib.pyplot as plt


def _read_index(ckpt_dir: str) -> dict:
    index_path = Path(ckpt_dir) / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing index file: {index_path}")
    with open(index_path, "r") as f:
        return json.load(f)


def _load_tensor(ckpt_dir: str, index: dict, key: str, device: str = "cpu") -> torch.Tensor:
    weight_map = index.get("weight_map", {})
    shard_name = weight_map.get(key)
    if shard_name is None:
        raise KeyError(f"Key not found in index: {key}")
    shard_path = Path(ckpt_dir) / shard_name
    if not shard_path.exists():
        raise FileNotFoundError(f"Shard not found: {shard_path}")
    with safe_open(str(shard_path), framework="pt", device=device) as f:
        return f.get_tensor(key)


def _infer_num_layers(index: dict) -> int:
    # Count layers by scanning keys like model.layers.{L}.self_attn.g_proj_2.weight
    weight_map = index.get("weight_map", {})
    layers = set()
    for k in weight_map.keys():
        if k.startswith("model.layers.") and ".self_attn.g_proj_2.weight" in k:
            try:
                parts = k.split(".")
                layers.add(int(parts[2]))
            except Exception:
                continue
    return (max(layers) + 1) if layers else 0


def compute_head_cosine_sim(mat: torch.Tensor) -> np.ndarray:
    """
    Compute cosine similarity matrix between rows of mat.
    mat: [H, D]
    returns: [H, H] numpy array in [-1, 1]
    """
    with torch.no_grad():
        x = mat.float()
        x = torch.nn.functional.normalize(x, p=2, dim=1)
        sim = x @ x.t()  # [H, H]
        return sim.cpu().numpy()


def visualize_layer(
    layer_idx: int,
    gate_slices: List[np.ndarray],
    out_path: Path,
    vmin: float = -1.0,
    vmax: float = 1.0,
    dpi: int = 180,
    cmap: str = "coolwarm",
) -> None:
    gate_names = ["cmp", "slc", "swa"]
    H = gate_slices[0].shape[0]
    fig, axes = plt.subplots(1, 3, figsize=(3 * 4.2, 4.2), constrained_layout=True)
    for i, (ax, gate_sim) in enumerate(zip(axes, gate_slices)):
        im = ax.imshow(gate_sim, vmin=vmin, vmax=vmax, cmap=cmap, origin="lower")
        ax.set_title(f"{gate_names[i]}")
        ax.set_xlabel("head idx")
        if i == 0:
            ax.set_ylabel("head idx")
        ax.set_xticks([0, H - 1])
        ax.set_yticks([0, H - 1])
        # Add a colorbar for each subplot for readability
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("cos", rotation=270, labelpad=10)
    fig.suptitle(f"Layer {layer_idx} — NSA Inter‑head Gate Similarity")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize NSA inter-head gate similarities from checkpoint")
    parser.add_argument("--ckpt_dir", type=str, default="ckpt/mixnsa/checkpoint-9800", help="Checkpoint directory with safetensors shards")
    parser.add_argument("--out_dir", type=str, default="nsa_results/gate_sims/mixnsa_9800", help="Directory to save figures")
    parser.add_argument("--dpi", type=int, default=180, help="Figure DPI")
    parser.add_argument("--vmin", type=float, default=-1.0, help="Heatmap min value")
    parser.add_argument("--vmax", type=float, default=1.0, help="Heatmap max value")
    args = parser.parse_args()

    ckpt_dir = args.ckpt_dir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index = _read_index(ckpt_dir)
    num_layers = _infer_num_layers(index)
    if num_layers == 0:
        raise RuntimeError("No layers with self_attn.g_proj_2.weight found in checkpoint index.")

    # Optionally read config for heads; otherwise infer per-layer from weight shape
    for L in range(num_layers):
        w_key = f"model.layers.{L}.self_attn.g_proj_2.weight"
        try:
            w = _load_tensor(ckpt_dir, index, w_key, device="cpu")  # [H*3, hidden]
        except KeyError:
            # Skip if layer missing gating (e.g., pure full attention layer)
            print(f"[warn] Missing key: {w_key} — skipping layer {L}")
            continue

        if w.ndim != 2:
            print(f"[warn] Unexpected shape for {w_key}: {tuple(w.shape)} — skipping")
            continue
        out_dim, hidden_dim = w.shape
        if out_dim % 3 != 0:
            print(f"[warn] Output dim {out_dim} not divisible by 3 for {w_key} — skipping")
            continue
        H = out_dim // 3

        # Split rows into [cmp, slc, swa], each shaped [H, hidden].
        # Important: g_proj_2 outputs are reshaped with `.view(..., num_heads, 3)`,
        # which means the last dimension (gate index) is contiguous.
        # Therefore, rows are ordered as: (head0, gate0), (head0, gate1), (head0, gate2),
        # (head1, gate0), (head1, gate1), (head1, gate2), ...
        # To extract per-gate weights, take every 3rd row with offsets 0,1,2.
        gate_rows = [w[i::3, :] for i in range(3)]
        # Compute cosine similarity per gate
        sims = [compute_head_cosine_sim(gr) for gr in gate_rows]

        # Save figure
        out_path = out_dir / f"layer_{L:02d}_gate_sims.png"
        visualize_layer(L, sims, out_path, vmin=args.vmin, vmax=args.vmax, dpi=args.dpi)
        print(f"[ok] Saved {out_path}")

    print(f"Done. Figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
