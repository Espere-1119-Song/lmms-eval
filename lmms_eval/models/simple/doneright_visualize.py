"""
Visualize inter-head gate similarities for MixNSA.

Inputs
- gates: dict mapping gate name to a 3D numpy array of shape (num_layers, num_heads, seq_len_or_samples).
         Required keys: "g_cmp", "g_slc", "g_swa".

For a chosen layer L, compute a head-by-head Pearson correlation matrix (H x H) per gate by
correlating head vectors along the last dimension, then visualize as three side-by-side heatmaps.

Usage (CLI)
  python -m lmms_eval.models.simple.doneright_visualize --npz path/to/gates.npz --layer 0 --save results/gate_corr_L0.png

The NPZ should contain arrays with keys: g_cmp, g_slc, g_swa shaped (L, H, S).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _ensure_numpy(x) -> np.ndarray:
    try:
        import torch  # lazy import for environments with torch

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        # torch not installed or other issue; fall back to returning as-is
        pass
    return np.asarray(x)


def _corr_heads_at_layer(arr: np.ndarray, layer: int) -> np.ndarray:
    """
    Compute Pearson correlation matrix (H x H) across heads at the given layer.

    arr: np.ndarray with shape (num_layers, num_heads, samples)
    layer: target layer index (supports negative indexing)
    """
    arr = _ensure_numpy(arr)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (L, H, S). Got shape: {arr.shape}")

    num_layers, num_heads, _ = arr.shape
    if not (-num_layers <= layer < num_layers):
        raise IndexError(f"Layer {layer} is out of bounds for num_layers={num_layers}")

    layer_data = arr[layer]  # (H, S)
    if layer_data.ndim != 2:
        raise ValueError(f"Expected (H, S) after indexing layer; got {layer_data.shape}")

    # np.corrcoef expects variables in rows when rowvar=True
    corr = np.corrcoef(layer_data, rowvar=True)
    # Replace NaNs that can appear if a head vector is constant
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    # Ensure diagonal is exactly 1.0 for sanity (unless all zeros)
    if corr.shape[0] == corr.shape[1]:
        np.fill_diagonal(corr, 1.0)
    return corr


def visualize_inter_head_gate_similarities(
    gates: Dict[str, np.ndarray],
    layer: int,
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple["matplotlib.figure.Figure", np.ndarray]:
    """
    Visualize inter-head Pearson correlations per gate at a given layer.

    - gates: dict with keys {"g_cmp", "g_slc", "g_swa"} and arrays (L, H, S)
    - layer: target layer index
    - save_path: optional path to save the figure (e.g., PNG)
    - show: whether to display the figure via plt.show()

    Returns (fig, axes) for further customization.
    """
    required = ("g_cmp", "g_slc", "g_swa")
    for k in required:
        if k not in gates:
            raise KeyError(f"Missing required gate '{k}' in gates dict")

    g_cmp = _ensure_numpy(gates["g_cmp"])  # (L, H, S)
    g_slc = _ensure_numpy(gates["g_slc"])
    g_swa = _ensure_numpy(gates["g_swa"])

    # Basic shape checks and consistency across gates
    if g_cmp.ndim != 3 or g_slc.ndim != 3 or g_swa.ndim != 3:
        raise ValueError(
            f"All gates must be 3D (L, H, S). Shapes: g_cmp={g_cmp.shape}, g_slc={g_slc.shape}, g_swa={g_swa.shape}"
        )
    if not (g_cmp.shape[0] == g_slc.shape[0] == g_swa.shape[0] and g_cmp.shape[1] == g_slc.shape[1] == g_swa.shape[1]):
        raise ValueError(
            f"Gate shapes disagree in L/H: g_cmp={g_cmp.shape}, g_slc={g_slc.shape}, g_swa={g_swa.shape}"
        )

    num_layers, num_heads, _ = g_cmp.shape
    if not (-num_layers <= layer < num_layers):
        raise IndexError(f"Layer {layer} out of bounds for L={num_layers}")

    # Compute correlation matrices per gate
    corr_cmp = _corr_heads_at_layer(g_cmp, layer)
    corr_slc = _corr_heads_at_layer(g_slc, layer)
    corr_swa = _corr_heads_at_layer(g_swa, layer)

    # Plotting
    import matplotlib.pyplot as plt

    # Use a compact default size; allow override via figsize
    if figsize is None:
        fig_w, fig_h = 9.0, 3.6
    else:
        fig_w, fig_h = figsize
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h), constrained_layout=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    gate_order = [("g_cmp", corr_cmp), ("g_slc", corr_slc), ("g_swa", corr_swa)]
    vmin, vmax = -1.0, 1.0
    cmap = "coolwarm"

    ims = []
    for ax, (name, corr) in zip(axes, gate_order):
        im = ax.imshow(corr, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
        ims.append(im)
        ax.set_title(f"{name} Gate")
        ax.set_xlabel("Head")
        ax.set_ylabel("Head")
        # Show a manageable number of ticks to keep the figure compact
        max_ticks = 24
        if num_heads <= max_ticks:
            ticks = np.arange(num_heads)
        else:
            step = int(np.ceil(num_heads / max_ticks))
            ticks = np.arange(0, num_heads, step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)

    # Shared colorbar across all subplots
    # Use the first image for colorbar mapping (same vmin/vmax)
    cbar = fig.colorbar(ims[0], ax=axes.ravel().tolist(), shrink=0.9)
    cbar.set_label("Correlation")

    fig.suptitle(f"NSA Inter-head Gate Similarities (Layer {layer})")
    # Caption centered below
    fig.text(0.5, 0.01, "Correlation between gate values per head for the NSA MQA model.", ha="center", va="center")

    # When using constrained_layout, the layout is handled automatically.

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()

    return fig, axes


def inference(gates: Dict[str, np.ndarray], layer: int, save_path: Optional[str] = None, show: bool = True, figsize: Optional[Tuple[float, float]] = None):
    """
    Thin wrapper matching the requested wording to "modify inference code".
    Delegates to visualize_inter_head_gate_similarities.
    """
    return visualize_inter_head_gate_similarities(gates=gates, layer=layer, save_path=save_path, show=show, figsize=figsize)


def visualize_gate_distributions(
    gates: Dict[str, np.ndarray],
    reduction: str = "flatten",
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
):
    """
    Plot "NSA Gate Value Distributions Across Layers" as grouped boxplots.

    - gates: dict with keys {"g_cmp", "g_slc", "g_swa"} and arrays (L, H, T), values in [0, 1]
    - reduction: 'flatten' to use all H*T values per layer; 'head_mean' to average across time per head first (H values)
    - save_path: optional path to save the figure; if None shows the plot
    - show: whether to plt.show()
    """
    required = ("g_cmp", "g_slc", "g_swa")
    for k in required:
        if k not in gates:
            raise KeyError(f"Missing required gate '{k}' in gates dict")

    g_cmp = _ensure_numpy(gates["g_cmp"])  # (L, H, T)
    g_slc = _ensure_numpy(gates["g_slc"])  # (L, H, T)
    g_swa = _ensure_numpy(gates["g_swa"])  # (L, H, T)

    if not (g_cmp.ndim == g_slc.ndim == g_swa.ndim == 3):
        raise ValueError(
            f"All gates must be 3D (L, H, T). Shapes: g_cmp={g_cmp.shape}, g_slc={g_slc.shape}, g_swa={g_swa.shape}"
        )
    if not (g_cmp.shape[:2] == g_slc.shape[:2] == g_swa.shape[:2]):
        raise ValueError(
            f"Gate shapes disagree in L/H: g_cmp={g_cmp.shape}, g_slc={g_slc.shape}, g_swa={g_swa.shape}"
        )

    L, H, T = g_cmp.shape
    if reduction not in {"flatten", "head_mean"}:
        raise ValueError("reduction must be 'flatten' or 'head_mean'")

    def layer_samples(arr: np.ndarray, li: int) -> np.ndarray:
        x = arr[li]
        if reduction == "flatten":
            x = x.reshape(-1)  # (H*T,)
        else:
            # head_mean: average over time per head -> (H,)
            x = np.nanmean(x, axis=1)
        # Filter NaNs if present
        if np.isnan(x).any():
            x = x[~np.isnan(x)]
        return x

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # Figure size scales with number of layers
    # Use a compact default width that scales mildly with layers and is capped.
    if figsize is None:
        fig_w = min(12.0, max(8.0, L * 0.5 + 2.0))
        fig_h = 4.8
        figsize = (fig_w, fig_h)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    base_positions = np.arange(L, dtype=float)
    width = 0.22
    positions_cmp = base_positions - width
    positions_slc = base_positions
    positions_swa = base_positions + width

    data_cmp = [layer_samples(g_cmp, li) for li in range(L)]
    data_slc = [layer_samples(g_slc, li) for li in range(L)]
    data_swa = [layer_samples(g_swa, li) for li in range(L)]

    def draw_boxes(data, positions, color):
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.2,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "red", "linewidth": 2.0},
        )
        for box in bp["boxes"]:
            box.set(facecolor=color, alpha=0.6, edgecolor=color)
        for whisk in bp["whiskers"]:
            whisk.set(color=color)
        for cap in bp["caps"]:
            cap.set(color=color)
        return bp

    draw_boxes(data_cmp, positions_cmp, "#1f77b4")  # blue
    draw_boxes(data_slc, positions_slc, "#2ca02c")  # green
    draw_boxes(data_swa, positions_swa, "#d62728")  # red

    ax.set_title("NSA Gate Value Distributions Across Layers")
    ax.set_ylabel("Gate Value")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(base_positions)
    ax.set_xticklabels([f"Layer {i}" for i in range(L)], rotation=30, ha="right")

    legend_patches = [
        Patch(facecolor="#1f77b4", edgecolor="#1f77b4", alpha=0.6, label="g_cmp"),
        Patch(facecolor="#2ca02c", edgecolor="#2ca02c", alpha=0.6, label="g_slc"),
        Patch(facecolor="#d62728", edgecolor="#d62728", alpha=0.6, label="g_swa"),
    ]
    ax.legend(handles=legend_patches, loc="upper right")

    fig.text(0.5, 0.01, "Distributions of gate values for NSA model.", ha="center", va="center", fontsize=9, color="gray")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Visualize NSA gates: correlations or distributions.")
    parser.add_argument("--npz", type=str, required=True, help="Path to a .npz with g_cmp, g_slc, g_swa arrays")
    parser.add_argument("--mode", type=str, default="corr", choices=["corr", "dist"], help="Visualization mode: 'corr' (inter-head correlations) or 'dist' (distributions)")
    parser.add_argument("--layer", type=int, default=0, help="Layer index for 'corr' mode (supports negative indices)")
    parser.add_argument("--reduction", type=str, default="flatten", choices=["flatten", "head_mean"], help="Reduction for 'dist' mode")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save the figure (PNG/SVG)")
    parser.add_argument("--fig_width", type=float, default=None, help="Optional figure width in inches")
    parser.add_argument("--fig_height", type=float, default=None, help="Optional figure height in inches")
    parser.add_argument("--no-show", action="store_true", help="Do not display the figure window")

    args = parser.parse_args()

    data = np.load(args.npz)
    gates = {k: data[k] for k in ("g_cmp", "g_slc", "g_swa") if k in data}
    missing = {k for k in ("g_cmp", "g_slc", "g_swa") if k not in gates}
    if missing:
        raise KeyError(f"Missing required arrays in NPZ: {sorted(missing)}")

    # Ensure result directory exists if save path provided
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)

    figsize = None
    if args.fig_width is not None or args.fig_height is not None:
        w = args.fig_width if args.fig_width is not None else 9.0
        h = args.fig_height if args.fig_height is not None else 3.6
        figsize = (w, h)

    if args.mode == "corr":
        inference(gates=gates, layer=args.layer, save_path=args.save, show=not args.no_show, figsize=figsize)
    else:
        visualize_gate_distributions(gates=gates, reduction=args.reduction, save_path=args.save, show=not args.no_show, figsize=figsize)
