"""
image_reconstruction.py  [v4 — each panel tight around its own data]
========================
Visualise VQ-VAE reconstructions vs. originals.

Panel layout
------------
  Left  — original trajectory, axes tight around original + padding.
  Right — reconstruction, axes tight around reconstruction + padding.

  Each panel is independently centred and scaled to its own bounding box.
  This guarantees the trajectory always fills the panel, never gets clipped,
  and is never lost in a corner.

  The MSE in the right panel title is the true geographic MSE (including
  any absolute position offset from the decoder).

Usage
-----
python image_reconstruction.py --pkl trajectories_fixed.pkl \\
       --pth vqvae_ep120_d128_k512_lp1.0_ll0.5_b0.05_0315_0305.pth \\
       --n_samples 200

Auto-selects the most recent vqvae*.pth if --pth is omitted.
"""

import argparse
import glob
import os
import pickle
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from _model_def import VQVAE


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(pth_path, device):
    ckpt  = torch.load(pth_path, map_location=device, weights_only=False)
    a     = ckpt["args"]
    model = VQVAE(
        in_channels    = 5,
        embedding_dim  = a["embedding_dim"],
        num_embeddings = a["num_embeddings"],
        num_classes    = ckpt["num_classes"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def reconstruct_all(model, x_tensor, device, batch=32):
    recons = []
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch, shuffle=False)
    for (xb,) in loader:
        xb = xb.to(device)
        _, recon_abs, *_ = model(xb)
        recons.append(recon_abs.cpu().numpy())
    return np.concatenate(recons, axis=0)   # (N, T, 2) normalised


# ---------------------------------------------------------------------------
# Axis helper — tight square window around any trajectory
# ---------------------------------------------------------------------------

def tight_limits(latlon: np.ndarray, pad_frac: float = 0.15,
                 min_span: float = 1e-4):
    """
    Return (xlim, ylim) that are a tight square window around latlon,
    centred on latlon's own bounding-box centre, with pad_frac padding.

    latlon : (T, 2)  [lat, lon] in degrees
    """
    lat = latlon[:, 0]
    lon = latlon[:, 1]

    lat_lo, lat_hi = lat.min(), lat.max()
    lon_lo, lon_hi = lon.min(), lon.max()

    lat_span = max(lat_hi - lat_lo, min_span)
    lon_span = max(lon_hi - lon_lo, min_span)

    # Square: use the larger of the two spans
    half = max(lat_span, lon_span) / 2.0 * (1.0 + pad_frac)

    # Centre on the bounding box midpoint (not centroid of points)
    clat = (lat_hi + lat_lo) / 2.0
    clon = (lon_hi + lon_lo) / 2.0

    xlim = (clon - half, clon + half)
    ylim = (clat - half, clat + half)
    return xlim, ylim


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def visualize_pair(orig_ll, recon_ll, step, label_str, mse, out_dir):
    """
    orig_ll, recon_ll : (T, 2)  real degrees [lat, lon]

    Each panel is independently tight around its own data.
    The trajectory always fills the panel completely.
    """
    os.makedirs(out_dir, exist_ok=True)

    orig_xlim,  orig_ylim  = tight_limits(orig_ll)
    recon_xlim, recon_ylim = tight_limits(recon_ll)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # ── Left: original ────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(orig_ll[:, 1], orig_ll[:, 0],
            "-o", color="steelblue", markersize=2, linewidth=1)
    ax.set_xlim(orig_xlim)
    ax.set_ylim(orig_ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Original  [{label_str}]", fontsize=9)
    ax.set_xlabel("Lon", fontsize=7)
    ax.set_ylabel("Lat", fontsize=7)
    ax.tick_params(labelsize=6)

    # ── Right: reconstruction tight around itself ─────────────────────────
    ax = axes[1]
    ax.plot(recon_ll[:, 1], recon_ll[:, 0],
            "-o", color="forestgreen", markersize=2, linewidth=1)
    ax.set_xlim(recon_xlim)
    ax.set_ylim(recon_ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Recon  MSE={mse:.5f}", fontsize=9)
    ax.set_xlabel("Lon", fontsize=7)
    ax.set_ylabel("Lat", fontsize=7)
    ax.tick_params(labelsize=6)

    plt.suptitle(f"Sample {step:04d}", fontsize=8, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{step:04d}.png"),
                dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_latest_checkpoint(directory="."):
    candidates = glob.glob(os.path.join(directory, "vqvae*.pth"))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",       default="trajectories_fixed.pkl")
    parser.add_argument("--pth",       default=None)
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--batch",     type=int, default=32)
    parser.add_argument("--out",       default=None)
    args = parser.parse_args()

    if args.pth is None:
        args.pth = find_latest_checkpoint(".")
        if args.pth is None:
            raise FileNotFoundError(
                "No vqvae*.pth in current directory. Pass --pth explicitly.")
        print(f"Auto-selected checkpoint : {args.pth}")
    else:
        print(f"Using checkpoint         : {args.pth}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device                   : {device}")

    with open(args.pkl, "rb") as f:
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

    # De-normalise to real degrees
    orig_deg  = sel_X.numpy()[:, :, :2] * (fs - fm) + fm
    recon_deg = recon_norm               * (fs - fm) + fm

    ts_str  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join("recon_images", ts_str)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving {n_vis} images → {out_dir}/")

    mse_all = []
    for step, (orig, recon, idx) in enumerate(
            zip(orig_deg, recon_deg, indices), start=1):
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
            print(f"  [{cname:>12s}]  mean MSE={mse_arr[mask].mean():.6f}  "
                  f"n={mask.sum()}")
    print(f"\nDone. Images in {out_dir}/")


if __name__ == "__main__":
    main()