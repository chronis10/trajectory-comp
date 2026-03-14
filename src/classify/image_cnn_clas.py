"""
image_cnn_clas.py
-----------------
Evaluates a trained ResNet-18 checkpoint on trajectory images.

Usage (from project root):
    python src/recon_image/image_cnn_clas.py
    python src/recon_image/image_cnn_clas.py --data data/processed/trajectories.pkl --runs 20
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
from torch.utils.data import DataLoader
from torchvision import models
import torch.nn as nn

_SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SRC))

from datasets_torch import FishingDataset
from train.train_image_cnn import TrajectoryImageDataset, IMAGE_SIZE

_ROOT     = Path(__file__).resolve().parent.parent.parent
CKPT_PATH = _ROOT / "trained" / "image_cnn.pth"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_NAMES = ["sailing", "fishing"]


def load_model():
    if not CKPT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CKPT_PATH}\n"
            "Run: python src/recon_image/train_image_cnn.py")
    ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return model


def run_eval(model, data_path: str):
    full_ds    = FishingDataset(data_path, window_size=64)
    _, test_idx = full_ds.split_by_traj_id(test_frac=0.2, seed=42)
    test_ds    = TrajectoryImageDataset(full_ds, list(test_idx), augment=False)
    loader     = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2)

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            y_pred.extend(model(imgs.to(DEVICE)).argmax(-1).cpu().numpy())
            y_true.extend(labels)

    f1  = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1]).astype(float)
    rs  = cm.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
    return f1, cm / rs


def evaluate(data_path: str, out: str = "image_cnn", n_runs: int = 1):
    out_path   = Path(out)
    out_dir    = out_path.parent if "/" in out or "\\" in out else _ROOT / "assets"
    out_prefix = out_path.name  if "/" in out or "\\" in out else out
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model()

    f1_list, cm_list = [], []
    for run in range(1, n_runs + 1):
        f1, cm_norm = run_eval(model, data_path)
        f1_list.append(f1)
        cm_list.append(cm_norm)
        print(f"  Run {run:>3}/{n_runs}  F1={f1:.4f}")

    f1_arr  = np.array(f1_list)
    cm_mean = np.mean(cm_list, axis=0)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_mean, display_labels=LABEL_NAMES)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title(f"ResNet-18 — F1={f1_arr.mean():.3f} ± {f1_arr.std():.3f}  ({n_runs} runs)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{out_prefix}_cm.png"); plt.close()

    results = {
        "n_runs":   n_runs,
        "f1_mean":  round(float(f1_arr.mean()), 6),
        "f1_std":   round(float(f1_arr.std()),  6),
        "f1_min":   round(float(f1_arr.min()),  6),
        "f1_max":   round(float(f1_arr.max()),  6),
        "f1_all":   [round(float(f), 6) for f in f1_list],
        "confusion_matrix_mean": {
            "labels": LABEL_NAMES,
            "values": [[round(float(cm_mean[i, j]), 6) for j in range(2)]
                       for i in range(2)],
        },
    }
    with open(out_dir / f"{out_prefix}_results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n  F1 mean : {results['f1_mean']:.4f}")
    print(f"  F1 std  : {results['f1_std']:.4f}")
    return f1_list, cm_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(_ROOT / "data" / "processed" / "trajectories.pkl"))
    parser.add_argument("--out",  default="image_cnn")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    evaluate(data_path=args.data, out=args.out, n_runs=args.runs)