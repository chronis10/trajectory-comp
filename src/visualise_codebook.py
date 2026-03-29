"""
visualise_codebook.py
=====================
UMAP visualisation of VQ-VAE codebook activations.

Runs code extraction on ALL windows (train + val). UMAP is fit on all
windows — more data gives a better manifold. The validation-only figure
slices the already-computed embedding; no second inference pass needed.

Seed must be 42 to match training (3060 train / 764 val).

Four figures
------------
1. umap_all.png          — all windows, val highlighted at full opacity,
                           train faded. Shows global codebook structure.
2. umap_val.png          — validation windows only. The held-out split:
                           no training signal, pure codebook geometry.
3. codebook_freq.png     — top-80 codes by activation count, stacked by class.
4. codebook_exclusive.png — codes that fire almost exclusively for one class.

Usage
-----
    python visualise_codebook.py --pth out/models/vqvae_ep120_...pth
    python visualise_codebook.py --pth out/models/...pth --out figures/cb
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
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))

from src._model_def import VQVAE
from src.config import add_config_arg, load_config, merge_cli, resolve_device

CLASS_COLOURS = {"fishing": "#1D9E75", "sailing": "#D85A30"}
ALPHA_SCATTER = 0.55
POINT_SIZE    = 12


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
# Figure 1 & 2 — UMAP scatter
# =============================================================================

def plot_umap(embedding, labels, class_names, title, out_path, val_mask=None):
    """
    Scatter plot coloured by class.
    If val_mask is provided, val points are full opacity and train points faded.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor("#F8F8F6")
    fig.patch.set_facecolor("white")

    for ci, name in enumerate(class_names):
        colour = CLASS_COLOURS.get(name, f"C{ci}")
        mask   = labels == ci

        if val_mask is not None:
            # Train: faded
            ax.scatter(embedding[mask & ~val_mask, 0],
                       embedding[mask & ~val_mask, 1],
                       c=colour, s=POINT_SIZE * 0.6, alpha=0.15,
                       linewidths=0, rasterized=True)
            # Val: full
            ax.scatter(embedding[mask & val_mask, 0],
                       embedding[mask & val_mask, 1],
                       c=colour, s=POINT_SIZE, alpha=ALPHA_SCATTER,
                       linewidths=0, rasterized=True,
                       label=f"{name} val (n={(mask & val_mask).sum()})")
        else:
            ax.scatter(embedding[mask, 0], embedding[mask, 1],
                       c=colour, s=POINT_SIZE, alpha=ALPHA_SCATTER,
                       linewidths=0, rasterized=True,
                       label=f"{name} (n={mask.sum()})")

    ax.set_title(title, fontsize=13, fontweight="medium", pad=10)
    ax.set_xlabel("UMAP dim 1", fontsize=10)
    ax.set_ylabel("UMAP dim 2", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {out_path}")


# =============================================================================
# Figure 3 — code frequency bar chart
# =============================================================================

def plot_code_frequency(indices, labels, class_names, num_embeddings, out_path, top_k=80):
    """Stacked bar: per-code activation count broken down by class."""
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
    ax.set_facecolor("#F8F8F6")

    bottom = np.zeros(top_k)
    for ci, name in enumerate(class_names):
        colour = CLASS_COLOURS.get(name, f"C{ci}")
        ax.bar(x, counts[:, ci], bottom=bottom, color=colour,
               alpha=0.85, width=0.85, label=name)
        bottom += counts[:, ci]

    ax.set_title(f"Top {top_k} most-activated codes — all windows",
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
    Dashed line at 0.9 — codes to the right are strongly class-specific.
    """
    counts = np.zeros((num_embeddings, len(class_names)), dtype=np.int64)
    for i, row in enumerate(indices):
        ci = labels[i]
        for code in row:
            counts[code, ci] += 1

    fig, axes = plt.subplots(1, len(class_names),
                             figsize=(5 * len(class_names), 5), sharey=False)
    if len(class_names) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    for ci, (name, ax) in enumerate(zip(class_names, axes)):
        colour    = CLASS_COLOURS.get(name, f"C{ci}")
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
        ax.set_facecolor("#F8F8F6")
        ax.grid(axis="x", linestyle="--", linewidth=0.4, alpha=0.5, color="#cccccc")
        ax.set_axisbelow(True)

    plt.suptitle("Codes scoring >0.9 fire almost exclusively for one class",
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
        description="UMAP visualisation of VQ-VAE codebook activations"
    )
    add_config_arg(parser)
    parser.add_argument("--pth",            required=True)
    parser.add_argument("--pkl",            default=None)
    parser.add_argument("--out",            default="figures/codebook")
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
    print("\nGenerating figures …")

    plot_umap(
        embedding, y, class_names,
        title    = "UMAP of VQ-VAE code histograms — all windows (val highlighted)",
        out_path = os.path.join(args.out, "umap_all.png"),
        val_mask = val_mask,
    )
    plot_umap(
        embedding[val_idx], y[val_idx], class_names,
        title    = "UMAP of VQ-VAE code histograms — validation set only (n=764)",
        out_path = os.path.join(args.out, "umap_val.png"),
        val_mask = None,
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