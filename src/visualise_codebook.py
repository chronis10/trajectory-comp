"""
visualise_codebook_v2.py
========================
Improved UMAP visualisation of VQ-VAE codebook activations.

Runs code extraction on ALL windows (train + val). UMAP is fit on all
windows — more data gives a better manifold. All slice-to-val figures
use the already-computed embedding; no second inference pass needed.

Seed must be 42 to match training (3060 train / 764 val).

Improvements over v1
--------------------
- Decision boundary drawn on the UMAP val plot (logistic regression in
  2D embedding space) so you can point at the line in the paper
- Sailing points drawn larger and on top so they are never buried
- Zoomed inset panel of the sailing cluster (paper-ready)
- Codebook frequency and exclusive-code charts recoloured to match

Four figures
------------
1. umap_val_boundary.png  — val set + logistic decision boundary in 2D
2. umap_all_inset.png     — all windows, val solid, train faded, inset zoom
3. codebook_freq.png      — top-80 codes stacked by class, all windows
4. codebook_exclusive.png — codes exclusive to each class, all windows

Usage
-----
    python visualise_codebook_v2.py --pth out/models/vqvae_ep120_...pth
    python visualise_codebook_v2.py --pth out/models/...pth \\
        --out figures/codebook_v2 --umap_neighbors 20
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))

from src._model_def import VQVAE
from src.config import add_config_arg, load_config, merge_cli, resolve_device

C_FISHING      = "#1f77b4"
C_SAILING      = "#ff7f0e"
ALPHA_FISHING  = 0.45
ALPHA_SAILING  = 0.90


# =============================================================================
# Split — seed=42 default matches training
# =============================================================================

def segment_split(seg_ids, val_frac, seed):
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val    = max(1, int(len(unique_segs) * val_frac))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


# =============================================================================
# Code extraction — ALL windows
# =============================================================================

@torch.no_grad()
def extract_code_indices(model, X, device, batch=64):
    """Returns (N, T) integer array of VQ code indices for ALL windows."""
    model.eval()
    all_idx = []
    loader  = DataLoader(TensorDataset(X), batch_size=batch, shuffle=False)
    for (xb,) in loader:
        xb     = xb.to(device)
        anchor = xb[:, 0:1, :2]
        x_rel  = xb.clone()
        x_rel[:, :, :2] = xb[:, :, :2] - anchor
        z_e    = model.encoder(x_rel)
        z_e    = model.pre_vq_ln(z_e)
        flat_z = z_e.reshape(-1, z_e.shape[-1])
        dist   = (
            flat_z.pow(2).sum(1, keepdim=True)
            + model.vq.embedding.pow(2).sum(1)
            - 2 * flat_z @ model.vq.embedding.t()
        )
        idx = dist.argmin(1).cpu().view(xb.shape[0], -1)
        all_idx.append(idx.numpy())
    return np.concatenate(all_idx, axis=0)


def codes_to_histograms(indices, num_embeddings):
    N, T  = indices.shape
    hists = np.zeros((N, num_embeddings), dtype=np.float32)
    for i, row in enumerate(indices):
        counts   = np.bincount(row, minlength=num_embeddings)
        hists[i] = counts / T
    return hists


# =============================================================================
# Figure 1 — UMAP val set with decision boundary
# =============================================================================

def plot_umap_with_boundary(embedding, labels, class_names, out_path):
    """
    UMAP scatter of the validation set with a logistic-regression decision
    boundary drawn directly on the 2D embedding space.

    The boundary is fit on the 2D UMAP coordinates — not the high-dim
    histograms — so it is a visual aid that reflects the actual geometry
    of the plot, not the classification result from the probe.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    fishing_idx = class_names.index("fishing")
    sailing_idx = class_names.index("sailing")
    fish_mask   = labels == fishing_idx
    sail_mask   = labels == sailing_idx

    # Fit boundary on 2D embedding
    scaler = StandardScaler()
    emb_s  = scaler.fit_transform(embedding)
    clf    = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    clf.fit(emb_s, labels)

    # Meshgrid for decision region
    pad  = 0.8
    x_min, x_max = embedding[:, 0].min() - pad, embedding[:, 0].max() + pad
    y_min, y_max = embedding[:, 1].min() - pad, embedding[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                         np.linspace(y_min, y_max, 400))
    Z = clf.predict(scaler.transform(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Decision region background — very faint
    cmap_bg = ListedColormap([
        (*matplotlib.colors.to_rgb(C_FISHING), 0.08),
        (*matplotlib.colors.to_rgb(C_SAILING), 0.08),
    ])
    ax.contourf(xx, yy, Z, alpha=1.0, cmap=cmap_bg, levels=[-0.5, 0.5, 1.5])
    ax.contour(xx, yy, Z, levels=[0.5], colors=["#555555"],
               linewidths=1.2, linestyles="--")

    # Fishing: blue, bottom layer
    ax.scatter(embedding[fish_mask, 0], embedding[fish_mask, 1],
               c=C_FISHING, s=18, alpha=ALPHA_FISHING, linewidths=0, zorder=2,
               label=f"fishing  (n={fish_mask.sum()})")
    # Sailing: orange, top layer, larger
    ax.scatter(embedding[sail_mask, 0], embedding[sail_mask, 1],
               c=C_SAILING, s=40, alpha=ALPHA_SAILING,
               linewidths=0.3, edgecolors="white", zorder=3,
               label=f"sailing  (n={sail_mask.sum()})")

    # Class centroid text labels
    for mask, name, colour in [
        (fish_mask, "fishing", C_FISHING),
        (sail_mask, "sailing", C_SAILING),
    ]:
        cx = embedding[mask, 0].mean()
        cy = embedding[mask, 1].mean()
        ax.text(cx, cy, name, fontsize=13, fontweight="bold", color=colour,
                ha="center", va="center",
                alpha=0.35 if name == "fishing" else 0.7, zorder=1)

    ax.set_title(
        "UMAP of VQ-VAE code histograms — validation set  (n=764)\n"
        "Dashed line: logistic decision boundary in 2D embedding space",
        fontsize=12, fontweight="medium", pad=10,
    )
    ax.set_xlabel("UMAP dim 1", fontsize=10)
    ax.set_ylabel("UMAP dim 2", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=10, framealpha=0.9, edgecolor="#cccccc", loc="upper left")
    ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.4, color="#aaaaaa")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {out_path}")


# =============================================================================
# Figure 2 — all windows with inset zoom on sailing cluster
# =============================================================================

def plot_umap_all_with_inset(embedding, labels, val_mask, class_names, out_path):
    """
    Full dataset UMAP with an inset zoomed into the sailing cluster.
    Train points faded, val points full opacity.
    """
    from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset

    fishing_idx = class_names.index("fishing")
    sailing_idx = class_names.index("sailing")

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for ci, (name, colour) in enumerate(
        [("fishing", C_FISHING), ("sailing", C_SAILING)]
    ):
        mask = labels == ci
        # Train: faded
        ax.scatter(embedding[mask & ~val_mask, 0],
                   embedding[mask & ~val_mask, 1],
                   c=colour, s=8, alpha=0.12, linewidths=0, zorder=1)
        # Val: full opacity
        val      = mask & val_mask
        size     = 40 if name == "sailing" else 18
        alpha    = ALPHA_SAILING if name == "sailing" else ALPHA_FISHING
        zorder   = 3 if name == "sailing" else 2
        ax.scatter(embedding[val, 0], embedding[val, 1],
                   c=colour, s=size, alpha=alpha,
                   linewidths=0.3 if name == "sailing" else 0,
                   edgecolors="white" if name == "sailing" else "none",
                   zorder=zorder,
                   label=f"{name} val (n={val.sum()})")

    # Zoomed inset on the sailing cluster (val only)
    sail_val = (labels == sailing_idx) & val_mask
    sail_emb = embedding[sail_val]
    pad = 0.5
    x0, x1 = sail_emb[:, 0].min() - pad, sail_emb[:, 0].max() + pad
    y0, y1 = sail_emb[:, 1].min() - pad, sail_emb[:, 1].max() + pad

    axins = zoomed_inset_axes(ax, zoom=3.5, loc="lower left",
                              bbox_to_anchor=(0.02, 0.02),
                              bbox_transform=ax.transAxes)
    axins.set_facecolor("#FFFDF5")

    fish_val  = (labels == fishing_idx) & val_mask
    in_region = (
        (embedding[fish_val, 0] >= x0) & (embedding[fish_val, 0] <= x1) &
        (embedding[fish_val, 1] >= y0) & (embedding[fish_val, 1] <= y1)
    )
    axins.scatter(embedding[fish_val][in_region, 0],
                  embedding[fish_val][in_region, 1],
                  c=C_FISHING, s=22, alpha=0.6, linewidths=0, zorder=2)
    axins.scatter(sail_emb[:, 0], sail_emb[:, 1],
                  c=C_SAILING, s=50, alpha=0.9,
                  linewidths=0.5, edgecolors="white", zorder=3)
    axins.set_xlim(x0, x1)
    axins.set_ylim(y0, y1)
    axins.set_xticks([])
    axins.set_yticks([])
    axins.set_title("sailing cluster", fontsize=8, pad=3,
                    color=C_SAILING, fontweight="bold")
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none",
               ec="#888888", linewidth=0.8, linestyle="--")

    ax.set_title(
        "UMAP of VQ-VAE code histograms — all windows  (n=3824)\n"
        "Faded: training set   ·   Solid: validation set",
        fontsize=12, fontweight="medium", pad=10,
    )
    ax.set_xlabel("UMAP dim 1", fontsize=10)
    ax.set_ylabel("UMAP dim 2", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=10, framealpha=0.9, edgecolor="#cccccc", loc="upper left")
    ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.4, color="#aaaaaa")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {out_path}")


# =============================================================================
# Figure 3 — code frequency bar chart
# =============================================================================

def plot_code_frequency(indices, labels, class_names, num_embeddings, out_path, top_k=80):
    """Stacked bar: per-code activation count broken down by class, all windows."""
    counts = np.zeros((num_embeddings, len(class_names)), dtype=np.int64)
    for i, row in enumerate(indices):
        ci = labels[i]
        for code in row:
            counts[code, ci] += 1

    total  = counts.sum(axis=1)
    order  = np.argsort(total)[::-1][:top_k]
    counts = counts[order]
    x      = np.arange(top_k)

    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFAFA")

    bottom = np.zeros(top_k)
    for ci, (name, colour) in enumerate(
        [("fishing", C_FISHING), ("sailing", C_SAILING)]
    ):
        ax.bar(x, counts[:, ci], bottom=bottom, color=colour,
               alpha=0.85, width=0.85, label=name)
        bottom += counts[:, ci]

    ax.set_title(f"Top {top_k} most-activated codes — fishing vs sailing breakdown  (all windows)",
                 fontsize=12, fontweight="medium", pad=8)
    ax.set_xlabel("Code rank (most used → least used)", fontsize=9)
    ax.set_ylabel("Total activations", fontsize=9)
    ax.set_xticks([])
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#cccccc")
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {out_path}")


# =============================================================================
# Figure 4 — class-exclusive codes
# =============================================================================

def plot_exclusive_codes(indices, labels, class_names, num_embeddings, out_path, top_n=20):
    """
    Horizontal bar chart of codes most exclusively used by each class.

    Exclusivity score for class c, code k:
        score = count(k, c) / (count(k, c) + count(k, other) + 1)

    Score near 1.0 → code fires almost exclusively for that class.
    Dashed line at 0.9.
    """
    counts = np.zeros((num_embeddings, len(class_names)), dtype=np.int64)
    for i, row in enumerate(indices):
        ci = labels[i]
        for code in row:
            counts[code, ci] += 1

    colours = [C_FISHING, C_SAILING]
    fig, axes = plt.subplots(1, len(class_names),
                             figsize=(5 * len(class_names), 5), sharey=False)
    if len(class_names) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    for ci, (name, ax) in enumerate(zip(class_names, axes)):
        colour    = colours[ci]
        other_sum = counts[:, [j for j in range(len(class_names)) if j != ci]].sum(axis=1)
        score     = counts[:, ci] / (counts[:, ci] + other_sum + 1)
        score[counts[:, ci] == 0] = 0.0

        top_codes  = np.argsort(score)[::-1][:top_n]
        top_scores = score[top_codes]

        y = np.arange(top_n)
        ax.barh(y, top_scores, color=colour, alpha=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"code {c}" for c in top_codes], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.axvline(0.9, color="#888888", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"{name} — most exclusive codes",
                     fontsize=11, fontweight="medium", pad=8)
        ax.set_xlabel("Exclusivity score", fontsize=9)
        ax.set_facecolor("#FAFAFA")
        ax.grid(axis="x", linestyle="--", linewidth=0.4, alpha=0.5, color="#cccccc")
        ax.set_axisbelow(True)

    plt.suptitle("Codes scoring >0.9 fire almost exclusively for one class  (all windows)",
                 fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {out_path}")


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Improved UMAP visualisation of VQ-VAE codebook activations"
    )
    add_config_arg(parser)
    parser.add_argument("--pth",            required=True)
    parser.add_argument("--pkl",            default=None)
    parser.add_argument("--out",            default="figures/codebook_v2")
    parser.add_argument("--batch",          type=int,   default=64)
    parser.add_argument("--val_split",      type=float, default=None)
    parser.add_argument("--seed",           type=int,   default=42,
                        help="Must match training seed (default: 42)")
    parser.add_argument("--umap_neighbors", type=int,   default=15)
    parser.add_argument("--umap_min_dist",  type=float, default=0.1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_cli(cfg, {"split.val_frac": args.val_split, "split.seed": args.seed})
    os.makedirs(args.out, exist_ok=True)

    device = torch.device(resolve_device(cfg.misc.device))
    print(f"Device : {device}  |  Seed : {cfg.split.seed}  |  Output : {args.out}/")

    # ── Load model ─────────────────────────────────────────────────────────
    ckpt = torch.load(args.pth, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    num_classes = len(class_names)
    saved = ckpt.get("args", {})
    get   = (lambda k, d: saved.get(k, d)) if isinstance(saved, dict) \
            else (lambda k, d: getattr(saved, k, d))

    model = VQVAE(
        in_channels     = 5,
        embedding_dim   = get("embedding_dim",   cfg.model.embedding_dim),
        num_embeddings  = get("num_embeddings",  cfg.model.num_embeddings),
        hidden_channels = get("hidden_channels", cfg.model.hidden_channels),
        num_classes     = num_classes,
        dead_threshold  = get("dead_threshold",  cfg.model.dead_threshold),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    num_embeddings = model.vq.num_embeddings
    print(f"Codebook : {num_embeddings} codes  |  Classes : {class_names}")

    # ── Load ALL data ──────────────────────────────────────────────────────
    pkl_path = args.pkl or cfg.paths.pkl
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X       = torch.tensor(data["X"], dtype=torch.float32)
    y       = np.array(data["y"])
    seg_ids = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))

    trn_idx, val_idx = segment_split(seg_ids, cfg.split.val_frac, cfg.split.seed)
    print(f"Train : {len(trn_idx)}  Val : {len(val_idx)}  (expect 764)")

    val_mask = np.zeros(len(X), dtype=bool)
    val_mask[val_idx] = True

    # ── Extract codes — ALL windows ────────────────────────────────────────
    print(f"\nExtracting codes for all {len(X)} windows …")
    all_indices = extract_code_indices(model, X, device, args.batch)
    all_hists   = codes_to_histograms(all_indices, num_embeddings)
    print(f"  done  shape={all_indices.shape}")

    # ── UMAP — fit on ALL windows ──────────────────────────────────────────
    try:
        import umap
    except ImportError:
        raise ImportError("pip install umap-learn")

    print(f"\nFitting UMAP on all {len(all_hists)} windows …")
    reducer   = umap.UMAP(
        n_neighbors  = args.umap_neighbors,
        min_dist     = args.umap_min_dist,
        n_components = 2,
        metric       = "cosine",
        random_state = cfg.split.seed,
        low_memory   = False,
    )
    embedding = reducer.fit_transform(all_hists)
    print(f"  done  embedding shape={embedding.shape}")

    # ── Figures ────────────────────────────────────────────────────────────
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        raise ImportError("pip install scikit-learn  (required for decision boundary)")

    print("\nGenerating figures …")
    plot_umap_with_boundary(
        embedding[val_idx], y[val_idx], class_names,
        os.path.join(args.out, "umap_val_boundary.png"),
    )
    plot_umap_all_with_inset(
        embedding, y, val_mask, class_names,
        os.path.join(args.out, "umap_all_inset.png"),
    )
    plot_code_frequency(
        all_indices, y, class_names, num_embeddings,
        os.path.join(args.out, "codebook_freq.png"), top_k=80,
    )
    plot_exclusive_codes(
        all_indices, y, class_names, num_embeddings,
        os.path.join(args.out, "codebook_exclusive.png"), top_n=20,
    )

    # ── Console summary ────────────────────────────────────────────────────
    counts_all = np.zeros((num_embeddings, num_classes), dtype=np.int64)
    for i, row in enumerate(all_indices):
        for code in row:
            counts_all[code, y[i]] += 1

    total_per_code = counts_all.sum(axis=1)
    print("\n── Codebook summary (all windows) ──")
    print(f"  Active codes : {(total_per_code > 0).sum()} / {num_embeddings}")
    for ci, name in enumerate(class_names):
        score = counts_all[:, ci] / (total_per_code + 1)
        print(f"  Codes >90% {name:<10}: {(score > 0.9).sum()}")
    shared = ((counts_all > 0).sum(axis=1) == num_classes).sum()
    print(f"  Codes shared by all classes : {shared}")
    print(f"\nAll figures → {args.out}/")


if __name__ == "__main__":
    main()