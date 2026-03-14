"""
Script 4: Visual comparison — original vs reconstructed trajectories
====================================================================
Saves a side-by-side PNG for each visualised window:
    Left  — original lat/lon path  (blue)
    Right — VQ-VAE reconstructed lat/lon path  (green)

Output: recon_images/<timestamp>/0001.png, 0002.png, …

Usage
-----
python image_reconstruction.py --pkl trajectories.pkl --pth vqvae.pth \
       --n_samples 200
"""

import argparse
import os
import pickle
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from _model_def import VQVAE


def load_model(pth_path, device):
    ckpt  = torch.load(pth_path, map_location=device, weights_only=False)
    a     = ckpt["args"]
    model = VQVAE(
        in_channels=5,
        embedding_dim=a["embedding_dim"],
        num_embeddings=a["num_embeddings"],
        num_classes=ckpt["num_classes"],
        seq_len=a.get("seq_len", 512),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def reconstruct_all(model, x_tensor, device, batch=32):
    """
    x_tensor : (N, T, 5)
    returns  : (N, T, 2)  — reconstructed lat/lon in normalised space
    """
    recons = []
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch, shuffle=False)
    for (xb,) in loader:
        xb = xb.to(device)
        # model returns (recon_rel, recon_abs, z_q, vq_loss, logits, pp)
        # recon_abs is absolute lat/lon — what we want for visualisation
        _, recon_abs, *_ = model(xb)
        recons.append(recon_abs.cpu().numpy())
    return np.concatenate(recons, axis=0)   # (N, T, 2)


def visualize_reconstruction(orig_latlon, recon_latlon, step, label_str, mse, out_dir):
    """
    orig_latlon, recon_latlon : (T, 2) in raw (de-normalised) degrees
    Both panels use the same axis bounds derived from the original trajectory.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Bounds from original + 20% padding
    lat_min, lat_max = orig_latlon[:, 0].min(), orig_latlon[:, 0].max()
    lon_min, lon_max = orig_latlon[:, 1].min(), orig_latlon[:, 1].max()
    lat_pad = max((lat_max - lat_min) * 0.2, 1e-4)
    lon_pad = max((lon_max - lon_min) * 0.2, 1e-4)

    # Make bounds square so shapes aren't distorted
    lat_span = (lat_max - lat_min) + 2 * lat_pad
    lon_span = (lon_max - lon_min) + 2 * lon_pad
    max_span = max(lat_span, lon_span)
    lat_ctr  = (lat_max + lat_min) / 2
    lon_ctr  = (lon_max + lon_min) / 2
    ylim = (lat_ctr - max_span / 2, lat_ctr + max_span / 2)
    xlim = (lon_ctr - max_span / 2, lon_ctr + max_span / 2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, data, color, title in [
        (axes[0], orig_latlon,  'steelblue',   f"Original  [{label_str}]"),
        (axes[1], recon_latlon, 'forestgreen', f"Reconstructed  MSE={mse:.5f}"),
    ]:
        ax.plot(data[:, 1], data[:, 0], '-o', color=color, markersize=2, linewidth=1)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Lon", fontsize=7)
        ax.set_ylabel("Lat", fontsize=7)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{step:04d}.png"), dpi=120, bbox_inches="tight")
    plt.close()


def find_latest_checkpoint(directory="."):
    """Return the most recently modified vqvae*.pth in directory."""
    import glob
    candidates = glob.glob(os.path.join(directory, "vqvae*.pth"))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",       default="trajectories.pkl")
    parser.add_argument("--pth",       default=None,
                        help="Checkpoint path. Auto-selects most recent vqvae*.pth if not set.")
    parser.add_argument("--n_samples", type=int, default=200,
                        help="Windows to visualise (0 = all)")
    parser.add_argument("--batch",     type=int, default=32)
    args = parser.parse_args()

    if args.pth is None:
        args.pth = find_latest_checkpoint(".")
        if args.pth is None:
            raise FileNotFoundError(
                "No vqvae*.pth found in current directory. "
                "Pass --pth path/to/checkpoint.pth explicitly."
            )
        print(f"Auto-selected checkpoint: {args.pth}")
    else:
        print(f"Using checkpoint: {args.pth}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    # X: (N, T, 5)
    X_norm = torch.tensor(data["X"], dtype=torch.float32)
    y      = data["y"]
    labels = data["labels"]
    raw_X  = data.get("raw_X", data["X"])   # (N, T, 5) un-normalised

    model, ckpt = load_model(args.pth, device)

    print(f"Reconstructing {len(X_norm)} windows …")
    X_recon_norm = reconstruct_all(model, X_norm, device, batch=args.batch)
    # X_recon_norm: (N, T, 2)  — normalised lat/lon

    # diagnostic
    print("\nNormalised value ranges (should be ~0–1):")
    for c, name in enumerate(["lat", "lon"]):
        print(f"  {name}: orig [{data['X'][:,:,c].min():.3f}, {data['X'][:,:,c].max():.3f}]  "
              f"recon [{X_recon_norm[:,:,c].min():.3f}, {X_recon_norm[:,:,c].max():.3f}]")

    # de-normalise lat/lon back to degrees
    fm = np.array(data["feat_min"])[:2]   # lat, lon mins
    fs = np.array(data["feat_max"])[:2]   # lat, lon maxs
    X_recon_raw = X_recon_norm * (fs - fm) + fm   # (N, T, 2)  real degrees

    # select windows to visualise
    n_total = len(raw_X)
    n_vis   = n_total if args.n_samples <= 0 else min(args.n_samples, n_total)
    indices = np.linspace(0, n_total - 1, n_vis, dtype=int)

    ts_str  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("recon_images", ts_str)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving {n_vis} images → {out_dir}/")

    mse_records = []

    for step, idx in enumerate(indices, start=1):
        orig_ll  = raw_X[idx, :, :2]       # (T, 2)  original lat/lon in degrees
        recon_ll = X_recon_raw[idx]         # (T, 2)  reconstructed lat/lon in degrees
        mse      = float(np.mean((orig_ll - recon_ll) ** 2))
        mse_records.append(mse)

        visualize_reconstruction(orig_ll, recon_ll, step, labels[y[idx]], mse, out_dir)

        if step % 50 == 0:
            print(f"  … {step}/{n_vis} saved")

    print(f"All images saved in {out_dir}/")

    # per-class MSE
    for ci, cname in enumerate(labels):
        mask = (y[indices] == ci)
        if mask.sum() > 0:
            print(f"  Mean MSE [{cname:>12s}]: {np.mean(np.array(mse_records)[mask]):.6f}  "
                  f"(n={mask.sum()})")

    # MSE heatmap (lat/lon only — 2 columns)
    mse_matrix = np.mean((raw_X[indices, :, :2] - X_recon_raw[indices]) ** 2, axis=1)
    fig, ax = plt.subplots(figsize=(4, max(3, n_vis // 6)))
    im = ax.imshow(mse_matrix, aspect="auto", cmap="hot_r", interpolation="nearest")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Lat", "Lon"])
    ax.set_title("Per-window MSE  (lat / lon)")
    plt.colorbar(im, ax=ax, label="MSE")
    plt.tight_layout()
    heat_path = os.path.join(out_dir, "mse_heatmap.png")
    fig.savefig(heat_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"MSE heatmap → {heat_path}")


if __name__ == "__main__":
    main()