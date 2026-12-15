"""
image_reconstruction.py
=======================
Visualise VQ-VAE reconstructions alongside originals.

Each sample produces a two-panel figure:
  Left  — original trajectory, axes tight around the original data.
  Right — reconstruction, axes independently tight around its own data.

Both panels are independently centred and scaled to their own bounding box
so the trajectory always fills the frame regardless of absolute position or
scale.  The MSE in the right-panel title is computed in geographic degree
units after de-normalisation.

Usage
-----
    python image_reconstruction.py --pth out/models/vqvae_ep120_...pth

    # Visualise more samples:
    python image_reconstruction.py --pth out/models/...pth --n_samples 400

    # Auto-select the most recently modified checkpoint:
    python image_reconstruction.py
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))

from src._model_def import VQVAE
from src.config import add_config_arg, load_config, resolve_device


# =============================================================================
# Model loading
# =============================================================================

def load_model(pth_path: str, device: torch.device) -> tuple[VQVAE, dict]:
    ckpt = torch.load(pth_path, map_location=device, weights_only=False)
    a    = ckpt["args"]

    # Support both flat dict (old format) and nested namespace (new format)
    get = (lambda k, d: a.get(k, d)) if isinstance(a, dict) else (lambda k, d: getattr(a, k, d))

    model = VQVAE(
        in_channels    = 5,
        embedding_dim  = get("embedding_dim",  128),
        num_embeddings = get("num_embeddings", 512),
        num_classes    = ckpt["num_classes"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


# =============================================================================
# Inference
# =============================================================================

@torch.no_grad()
def reconstruct_all(
    model: VQVAE,
    x_tensor: torch.Tensor,
    device: torch.device,
    batch: int = 32,
) -> np.ndarray:
    """Run the full model on x_tensor and return the absolute reconstructions."""
    recons = []
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch, shuffle=False)
    for (xb,) in loader:
        xb = xb.to(device)
        _, recon_abs, *_ = model(xb)
        recons.append(recon_abs.cpu().numpy())
    return np.concatenate(recons, axis=0)  # (N, T, 2)  normalised


# =============================================================================
# Axis helper
# =============================================================================

def tight_limits(
    latlon: np.ndarray,
    pad_frac: float = 0.15,
    min_span: float = 1e-4,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Return (xlim, ylim) as a tight square window around latlon.

    The window is centred on the bounding-box midpoint of latlon and
    expanded by pad_frac on each side.  The larger of the lat and lon
    spans is used for both axes so the aspect ratio is 1:1.

    latlon : (T, 2)  [lat, lon] in degrees
    """
    lat, lon = latlon[:, 0], latlon[:, 1]
    lat_span = max(lat.max() - lat.min(), min_span)
    lon_span = max(lon.max() - lon.min(), min_span)
    half     = max(lat_span, lon_span) / 2.0 * (1.0 + pad_frac)
    clat     = (lat.max() + lat.min()) / 2.0
    clon     = (lon.max() + lon.min()) / 2.0
    return (clon - half, clon + half), (clat - half, clat + half)


# =============================================================================
# Plotting
# =============================================================================

def visualize_pair(
    orig_ll:   np.ndarray,   # (T, 2)  real degrees [lat, lon]
    recon_ll:  np.ndarray,   # (T, 2)  real degrees [lat, lon]
    step:      int,
    label_str: str,
    mse:       float,
    out_dir:   str,
) -> None:
    """
    Save a two-panel figure: original (left) and reconstruction (right).

    Each panel has its own independent axis limits so both trajectories
    fill their respective frames.
    """
    os.makedirs(out_dir, exist_ok=True)

    orig_xlim,  orig_ylim  = tight_limits(orig_ll)
    recon_xlim, recon_ylim = tight_limits(recon_ll)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.plot(orig_ll[:, 1], orig_ll[:, 0], "-o",
            color="steelblue", markersize=2, linewidth=1)
    ax.set_xlim(orig_xlim)
    ax.set_ylim(orig_ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Original  [{label_str}]", fontsize=9)
    ax.set_xlabel("Lon", fontsize=7)
    ax.set_ylabel("Lat", fontsize=7)
    ax.tick_params(labelsize=6)

    ax = axes[1]
    ax.plot(recon_ll[:, 1], recon_ll[:, 0], "-o",
            color="forestgreen", markersize=2, linewidth=1)
    ax.set_xlim(recon_xlim)
    ax.set_ylim(recon_ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Recon  MSE={mse:.5f}", fontsize=9)
    ax.set_xlabel("Lon", fontsize=7)
    ax.set_ylabel("Lat", fontsize=7)
    ax.tick_params(labelsize=6)

    plt.suptitle(f"Sample {step:04d}", fontsize=8, y=1.01)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"{step:04d}.png"),
        dpi=120, bbox_inches="tight",
    )
    plt.close()


# =============================================================================
# Checkpoint discovery
# =============================================================================

def find_latest_checkpoint(directory: str = ".") -> str | None:
    """Return the most recently modified vqvae*.pth in directory, or None."""
    candidates = glob.glob(os.path.join(directory, "vqvae*.pth"))
    if not candidates:
        # Also check out/models/
        candidates = glob.glob(os.path.join(directory, "out", "models", "vqvae*.pth"))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise VQ-VAE trajectory reconstructions"
    )
    add_config_arg(parser)
    parser.add_argument("--pkl",       default=None)
    parser.add_argument("--pth",       default=None)
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--batch",     type=int, default=32)
    parser.add_argument("--out",       default=None, help="Output image directory")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.pth is None:
        args.pth = find_latest_checkpoint(".")
        if args.pth is None:
            raise FileNotFoundError(
                "No vqvae*.pth found.  Pass --pth explicitly."
            )
        print(f"Auto-selected checkpoint : {args.pth}")
    else:
        print(f"Using checkpoint         : {args.pth}")

    device = torch.device(resolve_device(cfg.misc.device))
    print(f"Device                   : {device}")

    pkl_path = args.pkl or cfg.paths.pkl
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X_norm = torch.tensor(data["X"], dtype=torch.float32)
    y_arr  = np.array(data["y"])
    labels = data["labels"]
    fm     = np.array(data["feat_min"])[:2]
    fs     = np.array(data["feat_max"])[:2]

    model, _ = load_model(args.pth, device)

    n_total = len(X_norm)
    n_vis   = n_total if args.n_samples <= 0 else min(args.n_samples, n_total)
    indices = np.linspace(0, n_total - 1, n_vis, dtype=int)

    sel_X = X_norm[indices]
    print(f"Running inference on {n_vis} windows …")
    recon_norm = reconstruct_all(model, sel_X, device, batch=args.batch)

    # De-normalise lat/lon to real degrees
    orig_deg  = sel_X.numpy()[:, :, :2] * (fs - fm) + fm
    recon_deg = recon_norm               * (fs - fm) + fm

    ts_str  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join("recon_images", ts_str)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving {n_vis} images → {out_dir}/")

    mse_all = []
    for step, (orig, recon, idx) in enumerate(zip(orig_deg, recon_deg, indices), start=1):
        label_str = labels[int(y_arr[idx])]
        mse       = float(np.mean((orig - recon) ** 2))
        mse_all.append((mse, int(y_arr[idx])))
        visualize_pair(orig, recon, step, label_str, mse, out_dir)
        if step % 50 == 0 or step == n_vis:
            print(f"  … {step}/{n_vis}")

    mse_arr = np.array([m for m, _ in mse_all])
    print(f"\nOverall mean MSE : {mse_arr.mean():.6f}")
    for ci, cname in enumerate(labels):
        mask = np.array([c == ci for _, c in mse_all])
        if mask.sum():
            print(
                f"  [{cname:>12s}]  mean MSE={mse_arr[mask].mean():.6f}"
                f"  n={mask.sum()}"
            )
    print(f"\nDone. Images in {out_dir}/")


if __name__ == "__main__":
    main()