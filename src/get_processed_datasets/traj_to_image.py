"""
traj_to_image.py
----------------
Renders a trajectory (T, 5) into an RGB image using matplotlib.

Encoding:
  lat/lon path  → polyline, segment by segment
  speed         → line width (normalized per-trajectory, 1–6)
  turn_rate     → color via 'RdYlGn_r' colormap
                  green = low turn rate (straight)
                  red   = high turn rate (turning)
                  normalized per-trajectory

Functions:
  render_trajectory(features, image_size=224) -> np.ndarray (H, W, 3) uint8
  render_comparison(original, reconstructed, image_size=224) -> np.ndarray (H, W*2, 3) uint8

Usage:
  from get_processed_datasets.traj_to_image import render_trajectory, render_comparison

  python src/get_processed_datasets/traj_to_image.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.collections as mc
import numpy as np

# ── core render function ──────────────────────────────────────────────────────

def render_trajectory(features: np.ndarray, image_size: int = 224) -> np.ndarray:
    """
    Render a (T, 5) trajectory array into an RGB image.

    Parameters
    ----------
    features   : (T, 5) float array — [lat, lon, speed, heading, turn_rate]
    image_size : output image is (image_size x image_size)

    Returns
    -------
    (image_size, image_size, 3) uint8 RGB array
    """
    T = len(features)
    if T < 2:
        return np.zeros((image_size, image_size, 3), dtype=np.uint8)

    lons     = features[:, 1].astype(np.float64)
    lats     = features[:, 0].astype(np.float64)
    speeds   = features[:, 2].astype(np.float64)
    headings = features[:, 3].astype(np.float64)

    # heading change per step → thickness (sharpness of turn)
    head_diff = np.abs(np.diff(headings, prepend=headings[0]))
    head_diff = np.abs((head_diff + np.pi) % (2 * np.pi) - np.pi)
    hd_range  = head_diff.max() - head_diff.min() or 1e-6
    widths    = 1.0 + 5.0 * (head_diff - head_diff.min()) / hd_range

    # speed → color: blue (slow) → red (fast)
    s_range  = speeds.max() - speeds.min() or 1e-6
    colors_n = (speeds - speeds.min()) / s_range
    cmap     = plt.get_cmap("coolwarm")

    segments   = [[(lons[i], lats[i]), (lons[i+1], lats[i+1])] for i in range(T - 1)]
    seg_colors = [cmap(colors_n[i]) for i in range(T - 1)]
    seg_widths = [widths[i]         for i in range(T - 1)]

    render_size = image_size * 4
    dpi         = 100
    fig_size    = render_size / dpi

    fig, ax = plt.subplots(figsize=(fig_size, fig_size), dpi=dpi)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    lc = mc.LineCollection(segments, colors=seg_colors,
                           linewidths=[w * 4 for w in seg_widths],
                           capstyle="round", joinstyle="round")
    ax.add_collection(lc)

    pad       = 0.05
    lon_range = lons.max() - lons.min() or 1e-6
    lat_range = lats.max() - lats.min() or 1e-6
    ax.set_xlim(lons.min() - pad * lon_range, lons.max() + pad * lon_range)
    ax.set_ylim(lats.min() - pad * lat_range, lats.max() + pad * lat_range)

    ax.plot(lons[0],  lats[0],  "o", color="dodgerblue", markersize=12, zorder=5)
    ax.plot(lons[-1], lats[-1], "o", color="white",      markersize=12, zorder=5)

    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    big = buf.reshape(render_size, render_size, 4)[:, :, :3]
    plt.close(fig)

    from PIL import Image as _PIL
    return np.array(_PIL.fromarray(big).resize((image_size, image_size), _PIL.LANCZOS))


# ── side-by-side comparison ───────────────────────────────────────────────────

def render_comparison(original: np.ndarray, reconstructed: np.ndarray,
                      image_size: int = 224,
                      label: str = "",
                      norm_mean: np.ndarray = None,
                      norm_std:  np.ndarray = None) -> np.ndarray:
    """
    Render original and reconstructed trajectories side by side.

    Parameters
    ----------
    original      : (T, 5) float array — raw features (NOT normalised)
    reconstructed : (T, 5) float array — model output. If still normalised,
                    pass norm_mean and norm_std to denormalise automatically.
    image_size    : height of each panel (output width = image_size * 2)
    label         : string shown in title e.g. "fishing | seed=0"
    norm_mean     : (5,) array — if provided, denormalise reconstructed
    norm_std      : (5,) array — if provided, denormalise reconstructed

    Returns
    -------
    (image_size, image_size * 2, 3) uint8 RGB array — left=original, right=recon
    """
    # denormalise reconstructed if stats provided
    recon = reconstructed.copy()
    if norm_mean is not None and norm_std is not None:
        recon = recon * norm_std + norm_mean

    img_orig  = render_trajectory(original,     image_size=image_size)
    img_recon = render_trajectory(recon,         image_size=image_size)

    # stitch side by side with a label bar on top
    bar_h  = 30
    canvas = np.zeros((image_size + bar_h, image_size * 2, 3), dtype=np.uint8)

    # white label bar
    canvas[:bar_h, :, :] = 40  # dark grey

    canvas[bar_h:, :image_size,  :] = img_orig
    canvas[bar_h:,  image_size:, :] = img_recon

    # write text via matplotlib into the bar
    fig, ax = plt.subplots(figsize=(image_size * 2 / 100, bar_h / 100), dpi=100)
    fig.patch.set_facecolor("#282828")
    ax.set_facecolor("#282828")
    ax.text(0.25, 0.5, "Original",      ha="center", va="center",
            color="dodgerblue", fontsize=9, transform=ax.transAxes)
    ax.text(0.75, 0.5, "Reconstructed", ha="center", va="center",
            color="limegreen",  fontsize=9, transform=ax.transAxes)
    if label:
        ax.text(0.5, 0.5, f"  [{label}]", ha="center", va="center",
                color="white", fontsize=8, transform=ax.transAxes, alpha=0.7)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    bar = buf.reshape(bar_h, image_size * 2, 4)[:, :, :3]
    plt.close(fig)

    canvas[:bar_h, :, :] = bar
    return canvas


# ── __main__: render originals + recon comparisons ───────────────────────────

if __name__ == "__main__":
    import pickle
    import torch

    _ROOT    = Path(__file__).resolve().parent.parent.parent
    pkl_path = _ROOT / "data" / "processed" / "trajectories.pkl"
    ckpt_path = _ROOT / "trained" / "trajectory_vqvae.pth"
    out_dir  = _ROOT / "assets" / "sample_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pkl_path.exists():
        print(f"Pickle not found: {pkl_path}")
        sys.exit(1)

    with open(pkl_path, "rb") as f:
        records = pickle.load(f)

    from PIL import Image as PILImage

    # ── if checkpoint exists, also render reconstructions ────────────────────
    model      = None
    norm_mean  = None
    norm_std   = None

    if ckpt_path.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from models import TrajectoryVQVAE

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt   = torch.load(ckpt_path, map_location=device)
        sd     = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        norm_mean = np.array(ckpt.get("norm_mean", [0.0] * 5), dtype=np.float32)
        norm_std  = np.array(ckpt.get("norm_std",  [1.0] * 5), dtype=np.float32)

        model = TrajectoryVQVAE(
            input_dim      = ckpt.get("input_dim",      5),
            embedding_dim  = ckpt.get("embedding_dim",  64),
            num_embeddings = ckpt.get("num_embeddings", 512),
            commitment_cost= 0.25,
            num_classes    = ckpt.get("num_classes",    2),
        ).to(device)
        model.load_state_dict(sd)
        model.eval()
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print("No checkpoint found — rendering originals only.")

    sailing = [r for r in records if r["label"] == 0][:4]
    fishing = [r for r in records if r["label"] == 1][:4]

    for i, rec in enumerate(sailing + fishing):
        lbl      = "sailing" if rec["label"] == 0 else "fishing"
        features = rec["features"]    # (512, 5) — full trajectory

        # always save original
        img_orig = render_trajectory(features, image_size=512)
        PILImage.fromarray(img_orig).save(str(out_dir / f"{lbl}_{i:02d}_orig.png"))

        # save comparison if model available
        if model is not None:
            # take a 64pt window from the middle
            start   = len(features) // 2 - 32
            window  = features[start:start + 64].copy()
            window[:, 0] -= window[0, 0]
            window[:, 1] -= window[0, 1]

            nm  = torch.tensor(norm_mean, device=device)
            ns  = torch.tensor(norm_std,  device=device)
            x_t = torch.tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
            x_n = (x_t - nm) / ns

            with torch.no_grad():
                x_recon_n, _, _ = model(x_n)

            recon_norm = x_recon_n.squeeze(0).cpu().numpy()

            comp = render_comparison(
                original      = window,
                reconstructed = recon_norm,
                image_size    = 512,
                label         = f"{lbl} sample {i}",
                norm_mean     = norm_mean,
                norm_std      = norm_std,
            )
            PILImage.fromarray(comp).save(
                str(out_dir / f"{lbl}_{i:02d}_comparison.png"))
            print(f"  saved comparison: {lbl}_{i:02d}_comparison.png")
        else:
            print(f"  saved original:   {lbl}_{i:02d}_orig.png")

    print(f"\nDone. Check {out_dir}")