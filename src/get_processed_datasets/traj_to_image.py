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

Function:
  render_trajectory(features, image_size=224) -> np.ndarray (H, W, 3) uint8

Usage:
  from get_processed_datasets.traj_to_image import render_trajectory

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

    lons      = features[:, 1].astype(np.float64)
    lats      = features[:, 0].astype(np.float64)
    speeds    = features[:, 2].astype(np.float64)
    headings  = features[:, 3].astype(np.float64)

    # heading change per step → thickness (sharpness of turn)
    head_diff = np.abs(np.diff(headings, prepend=headings[0]))
    # wrap to [-pi, pi]
    head_diff = np.abs((head_diff + np.pi) % (2 * np.pi) - np.pi)
    hd_range  = head_diff.max() - head_diff.min() or 1e-6
    widths    = 1.0 + 5.0 * (head_diff - head_diff.min()) / hd_range

    # speed → color: blue (slow) → red (fast)
    s_range  = speeds.max() - speeds.min() or 1e-6
    colors_n = (speeds - speeds.min()) / s_range

    cmap = plt.get_cmap("coolwarm")

    segments = [
        [(lons[i], lats[i]), (lons[i+1], lats[i+1])]
        for i in range(T - 1)
    ]
    seg_colors = [cmap(colors_n[i]) for i in range(T - 1)]
    seg_widths = [widths[i]         for i in range(T - 1)]

    # render at 4x then downscale for antialiasing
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

    pad = 0.05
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

    # downscale with LANCZOS for clean antialiasing
    from PIL import Image as _PIL
    img = np.array(_PIL.fromarray(big).resize((image_size, image_size), _PIL.LANCZOS))
    return img


# ── __main__: render samples from trajectories.pkl ───────────────────────────

if __name__ == "__main__":
    import pickle

    _ROOT    = Path(__file__).resolve().parent.parent.parent
    pkl_path = _ROOT / "data" / "processed" / "trajectories.pkl"
    out_dir  = _ROOT / "assets" / "sample_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pkl_path.exists():
        print(f"Pickle not found: {pkl_path}")
        sys.exit(1)

    with open(pkl_path, "rb") as f:
        records = pickle.load(f)

    sailing = [r for r in records if r["label"] == 0][:4]
    fishing = [r for r in records if r["label"] == 1][:4]

    from PIL import Image as PILImage
    for i, rec in enumerate(sailing + fishing):
        lbl  = "sailing" if rec["label"] == 0 else "fishing"
        img  = render_trajectory(rec["features"], image_size=512)
        path = out_dir / f"{lbl}_{i:02d}.png"
        PILImage.fromarray(img).save(str(path))
        print(f"  saved {path}")

    print(f"\nDone. Check {out_dir}")