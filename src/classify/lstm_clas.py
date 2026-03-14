"""
lstm_clas.py
------------
Evaluates a trained BiLSTM checkpoint on any fishing trajectory pickle.
Mirrors traj_clas.py — same --data, --out, --runs interface.

Usage (from project root):
    python src/test/lstm_clas.py --data data/processed/trajectories.pkl
    python src/test/lstm_clas.py --data data/processed/static_windows_128.pkl --out results/static_128
    python src/test/lstm_clas.py --data data/processed/trajectories.pkl --runs 20
"""

import argparse
import json
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets_torch import FishingDataset
from models         import BiLSTMClassifier, TrajArrayDataset

_ROOT     = Path(__file__).resolve().parent.parent.parent
CKPT_PATH = _ROOT / "trained" / "lstm.pth"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_NAMES = ["sailing", "fishing"]


def load_model(ckpt_path: Path):
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run: python src/train/train_lstm.py --data <pickle>"
        )
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model = BiLSTMClassifier(
        input_dim   = ckpt.get("input_dim",   5),
        hidden_size = ckpt.get("hidden_size", 128),
        num_layers  = ckpt.get("num_layers",  2),
        num_classes = ckpt.get("num_classes", 2),
    ).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_test_data(data_path: str, ckpt: dict):
    """
    Reproduce the exact same test split used during training
    using the saved test_idx from the checkpoint.
    """
    ds = FishingDataset(data_path)

    all_features = np.array(ds.features)
    all_labels   = np.array([
        int(np.array(ds.point_labels[i]).mean() >= 0.5)
        for i in range(len(ds.features))
    ])

    test_idx = ckpt.get("test_idx", None)
    if test_idx is None:
        # fallback: reproduce split with same seed
        print("  Warning: no test_idx in checkpoint, reproducing split with seed=42")
        _, test_idx = ds.split_by_traj_id(test_frac=0.2, seed=42)

    test_ds = TrajArrayDataset(all_features[test_idx], all_labels[test_idx])
    print(f"  Test windows: {len(test_ds)}")
    return test_ds


def run_eval(model, test_ds):
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.extend(model(x.to(DEVICE)).argmax(-1).cpu().numpy())
            trues.extend(y.numpy())
    f1  = f1_score(trues, preds, average="macro", zero_division=0)
    cm  = confusion_matrix(trues, preds, labels=[0, 1])
    rs  = cm.sum(axis=1, keepdims=True).astype(float)
    rs[rs == 0] = 1.0
    return float(f1), (cm / rs)


def save_outputs(f1_list, cm_list, out_dir: Path, out_prefix: str):
    n_runs   = len(f1_list)
    f1_arr   = np.array(f1_list)
    cm_mean  = np.mean(cm_list, axis=0)

    # confusion matrix image
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_mean, display_labels=LABEL_NAMES)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title(f"LSTM Avg Confusion Matrix ({n_runs} runs) — F1={f1_arr.mean():.3f} ± {f1_arr.std():.3f}")
    plt.tight_layout()
    img_path = out_dir / f"{out_prefix}_avg.png"
    plt.savefig(img_path); plt.close()
    print(f"Confusion matrix → {img_path}")

    # JSON
    results = {
        "n_runs":      n_runs,
        "label_names": LABEL_NAMES,
        "f1_mean":     round(float(f1_arr.mean()), 6),
        "f1_std":      round(float(f1_arr.std()),  6),
        "f1_min":      round(float(f1_arr.min()),  6),
        "f1_max":      round(float(f1_arr.max()),  6),
        "f1_per_run":  [round(float(f), 6) for f in f1_list],
        "confusion_matrix_mean": {
            "rows": LABEL_NAMES, "cols": LABEL_NAMES,
            "values": [[round(float(cm_mean[i, j]), 6) for j in range(2)]
                       for i in range(2)],
        },
    }
    json_path = out_dir / f"{out_prefix}_avg.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results JSON    → {json_path}")
    return results


def evaluate(data_path: str, out: str, n_runs: int = 1):
    # resolve output dir and prefix
    p = Path(out)
    if p.is_absolute() or "/" in out or "\\" in out:
        out_dir, out_prefix = p.parent, p.name
    else:
        out_dir, out_prefix = _ROOT / "assets", out
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model(CKPT_PATH)
    test_ds     = load_test_data(data_path, ckpt)

    f1_list, cm_list = [], []
    for run in range(1, n_runs + 1):
        f1, cm_norm = run_eval(model, test_ds)
        f1_list.append(f1)
        cm_list.append(cm_norm)
        print(f"  Run {run:>3}/{n_runs}  F1={f1:.4f}")

    results = save_outputs(f1_list, cm_list, out_dir, out_prefix)

    print(f"\n══ LSTM Results ({'%d runs' % n_runs}) ═══════════════")
    print(f"  F1 mean : {results['f1_mean']:.4f}")
    print(f"  F1 std  : {results['f1_std']:.4f}")
    print(f"  F1 range: [{results['f1_min']:.4f}, {results['f1_max']:.4f}]")
    print(f"═══════════════════════════════════════════════════")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(_ROOT / "data" / "processed" / "trajectories.pkl"))
    parser.add_argument("--out",  default="lstm")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    evaluate(data_path=args.data, out=args.out, n_runs=args.runs)


if __name__ == "__main__":
    main()