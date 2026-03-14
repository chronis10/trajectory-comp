"""
traj_clas.py
------------
Evaluates a trained TrajectoryVQVAE checkpoint on any fishing pickle.

Standalone usage (from project root):
    python src/test/traj_clas.py --data data/processed/trajectories.pkl
    python src/test/traj_clas.py --data data/processed/static_windows_128.pkl --out results/static_128

Importable usage (from compare_methods.py):
    from test.traj_clas import evaluate
    f1, cm_norm = evaluate(data_path=..., out=..., model=trained_model)
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets_torch import FishingDataset, SyntheticTrajectoryDataset
from models import TrajectoryVQVAE

_ROOT   = Path(__file__).resolve().parent.parent.parent
TRAINED = _ROOT / "trained"
CKPT    = TRAINED / "trajectory_vqvae.pth"
LABEL_NAMES = ["sailing", "fishing"]


def visualize_reconstruction(model, dataset, device, out_dir: Path, out_prefix: str,
                              num_images: int = 6):
    """
    Save side-by-side original vs reconstructed trajectory plots.

    normalize_window() (from base_dataset.py) only subtracts the first point
    lat/lon from cols 0 and 1. Speed/heading/turn_rate are untouched.
    So denormalization = add first point lat/lon back to cols 0 and 1.

    We plot raw original on the left, denormalized reconstruction on the right.
    Both are in real GPS coordinate space.
    """
    from datasets_torch.base_dataset import normalize_window

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    # unwrap Subset → FishingDataset
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_ds  = dataset.dataset
        idx_list = list(dataset.indices)[:num_images]
    else:
        base_ds  = dataset
        idx_list = list(range(min(num_images, len(dataset))))

    for plot_i, idx in enumerate(idx_list):
        raw = base_ds.features[idx].astype(np.float32)  # (T, 5) raw GPS

        # mental test: normalize_window subtracts raw[0,0] from col 0
        #              and raw[0,1] from col 1, leaves cols 2-4 unchanged
        lat0, lon0 = float(raw[0, 0]), float(raw[0, 1])
        x_norm = normalize_window(raw)                   # (T, 5) origin-centred

        x_t = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            x_recon_norm, _, _ = model(x_t)
        x_recon = x_recon_norm[0].cpu().numpy().copy()

        # mental test: add first point back to restore GPS coords
        x_recon[:, 0] += lat0
        x_recon[:, 1] += lon0

        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].plot(raw[:, 1], raw[:, 0], "-o", color="blue",  markersize=3, linewidth=1)
        axes[0].set_title("Original")
        axes[0].axis("equal")
        axes[0].axis("off")

        axes[1].plot(x_recon[:, 1], x_recon[:, 0], "-o", color="green", markersize=3, linewidth=1)
        axes[1].set_title("Reconstructed")
        axes[1].axis("equal")
        axes[1].axis("off")

        plt.tight_layout()
        plt.savefig(out_dir / f"{out_prefix}_recon_{plot_i:04d}.png", dpi=100)
        plt.close()

    print(f"  Reconstruction plots → {out_dir}/{out_prefix}_recon_*.png")


def evaluate(data_path: str = None,
             use_synthetic: bool = False,
             out: str = "fishing",
             model=None):
    """
    Evaluate VQ-VAE on a fishing pickle.

    Parameters
    ----------
    data_path     : path to pickle
    use_synthetic : use synthetic dataset instead
    out           : output path prefix
    model         : if provided, skip checkpoint loading and use directly.

    Returns
    -------
    (f1, cm_norm) — macro F1 float and normalised 2x2 confusion matrix ndarray.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path   = Path(out)
    out_dir    = out_path.parent if (out_path.is_absolute() or "/" in out or "\\" in out) \
                 else _ROOT / "assets"
    out_prefix = out_path.name if (out_path.is_absolute() or "/" in out or "\\" in out) \
                 else out
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load model if not passed in ──────────────────────────────────────────
    if model is None:
        if not CKPT.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {CKPT}\nRun: python src/train/train_traj.py")
        ckpt = torch.load(CKPT, map_location=device)
        sd          = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        num_classes = ckpt.get("num_classes",    2)
        emb_dim     = ckpt.get("embedding_dim",  64)
        num_emb     = ckpt.get("num_embeddings", 512)
        inp_dim     = ckpt.get("input_dim",      5)
        model = TrajectoryVQVAE(
            input_dim=inp_dim, embedding_dim=emb_dim,
            num_embeddings=num_emb, commitment_cost=0.25,
            num_classes=num_classes,
        ).to(device)
        model.load_state_dict(sd)

    model.eval()

    # ── build test set ───────────────────────────────────────────────────────
    if use_synthetic:
        full_dataset = SyntheticTrajectoryDataset(
            num_trajectories=10000, trajectory_length=512,
            window_sizes=[64], abnormal_prob=0.3)
        num_classes = len(full_dataset.pattern_to_label)
        label_names = list(full_dataset.pattern_to_label.keys())
        n_train     = int(0.8 * len(full_dataset))
        test_dataset = Subset(full_dataset, list(range(n_train, len(full_dataset))))
    else:
        num_classes  = 2
        label_names  = LABEL_NAMES
        full_dataset = FishingDataset(data_path, window_size=64)
        _, test_idx  = full_dataset.split_by_traj_id(test_frac=0.2, seed=42)
        test_dataset = Subset(full_dataset, test_idx)
        print(f"  Evaluating on {len(test_dataset)} test records")

    loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    # ── inference ────────────────────────────────────────────────────────────
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, _, labels in loader:
            if isinstance(x, (list, tuple)):
                x = x[-1]
            _, _, logits = model(x.to(device))
            y_true.extend(labels.numpy())
            y_pred.extend(logits.argmax(1).cpu().numpy())

    # ── reconstruction visualisation (first 6 test samples) ────────────────────
    try:
        visualize_reconstruction(model, test_dataset, device, out_dir, out_prefix)
    except Exception as e:
        print(f"  Recon visualisation skipped: {e}")

    # ── metrics ──────────────────────────────────────────────────────────────
    all_labels = list(range(num_classes))
    f1         = float(f1_score(y_true, y_pred, average="macro",
                                labels=all_labels, zero_division=0))
    cm         = confusion_matrix(y_true, y_pred, labels=all_labels)
    rs         = cm.sum(axis=1, keepdims=True).astype(float)
    rs[rs == 0] = 1.0
    cm_norm    = cm.astype(float) / rs

    print(f"  F1 Score (macro): {f1:.4f}")

    # ── save PNG ─────────────────────────────────────────────────────────────
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title(f"VQ-VAE — {out_prefix}  F1={f1:.4f}")
    plt.tight_layout()
    img_path = out_dir / f"{out_prefix}_confusion_matrix.png"
    plt.savefig(img_path); plt.close()
    print(f"  Confusion matrix → {img_path}")

    # ── save JSON ─────────────────────────────────────────────────────────────
    results = {
        "f1_macro":    round(f1, 6),
        "label_names": label_names,
        "confusion_matrix": {
            "rows":   label_names,
            "cols":   label_names,
            "values": [[round(float(cm_norm[i, j]), 6) for j in range(num_classes)]
                       for i in range(num_classes)],
        },
    }
    json_path = out_dir / f"{out_prefix}_results.json"
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"  Results JSON    → {json_path}")

    return f1, cm_norm


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out",       default="fishing")
    args = parser.parse_args()
    evaluate(data_path=args.data, use_synthetic=args.synthetic, out=args.out)