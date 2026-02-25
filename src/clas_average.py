"""
clas_average.py
---------------
Runs the classifier N times and reports stable average performance.

Because FishingTrajectoryDataset.__getitem__ picks a random window position
on every call, a single evaluation run has variance. This script runs the
full evaluation N times on the same test trajectories and reports:
  - Mean +/- std macro F1
  - Element-wise averaged confusion matrix  → assets/avg_confusion_matrix.png
  - Full results                            → assets/avg_results.json

Usage (from project root):
  python src/clas_average.py --real
  python src/clas_average.py --real --runs 30
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traj_clas import _build_test_loader, _load_model, _single_pass

_ROOT  = Path(__file__).resolve().parent.parent
ASSETS = _ROOT / "assets"


def run_average(use_real_data: bool = True, n_runs: int = 20) -> dict:
    """
    Call the classifier n_runs times, collect F1 + confusion matrix per run,
    then return and save the averaged results.
    """
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_loader, num_classes, label_names = _build_test_loader(use_real_data)
    model, num_classes = _load_model(num_classes, device)
    label_names = (label_names if len(label_names) == num_classes
                   else [str(i) for i in range(num_classes)])

    print(f"Running {n_runs} evaluation passes...")

    f1_scores = []
    cm_stack  = []

    for run in range(1, n_runs + 1):
        f1, cm_norm = _single_pass(model, test_loader, num_classes, device)
        f1_scores.append(f1)
        cm_stack.append(cm_norm)
        print(f"  Run {run:>3}/{n_runs}  F1={f1:.4f}")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    mean_f1 = float(np.mean(f1_scores))
    std_f1  = float(np.std(f1_scores))
    mean_cm = np.mean(cm_stack, axis=0)   # (num_classes, num_classes)

    print(f"\n{'─' * 44}")
    print(f"Results over {n_runs} runs:")
    print(f"  F1 mean : {mean_f1:.4f}")
    print(f"  F1 std  : {std_f1:.4f}")
    print(f"  F1 min  : {min(f1_scores):.4f}")
    print(f"  F1 max  : {max(f1_scores):.4f}")
    print(f"{'─' * 44}")
    print("\nAveraged confusion matrix (rows=true, cols=pred):")
    header = " " * 14 + "  ".join(f"{n:>10}" for n in label_names)
    print(header)
    for i, row_name in enumerate(label_names):
        row = "  ".join(f"{mean_cm[i, j]:>10.1%}" for j in range(num_classes))
        print(f"  {row_name:12s}  {row}")

    # ── Save confusion matrix image ────────────────────────────────────────────
    ASSETS.mkdir(parents=True, exist_ok=True)
    from sklearn.metrics import ConfusionMatrixDisplay
    disp = ConfusionMatrixDisplay(confusion_matrix=mean_cm,
                                  display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title(f"Avg Confusion Matrix ({n_runs} runs) — F1 = {mean_f1:.3f} ± {std_f1:.3f}")
    plt.tight_layout()
    img_path = ASSETS / "avg_confusion_matrix.png"
    plt.savefig(img_path)
    plt.close()
    print(f"\nConfusion matrix saved to {img_path}")

    # ── Build results dict ─────────────────────────────────────────────────────
    results = {
        "n_runs":        n_runs,
        "label_names":   label_names,
        "f1_mean":       round(mean_f1, 6),
        "f1_std":        round(std_f1,  6),
        "f1_min":        round(min(f1_scores), 6),
        "f1_max":        round(max(f1_scores), 6),
        "f1_per_run":    [round(f, 6) for f in f1_scores],
        "confusion_matrix_mean": {
            "rows": label_names,
            "cols": label_names,
            "values": [[round(float(mean_cm[i, j]), 6)
                        for j in range(num_classes)]
                       for i in range(num_classes)],
        },
    }

    # ── Save JSON ──────────────────────────────────────────────────────────────
    json_path = ASSETS / "avg_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results JSON saved to {json_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Average the classifier over N runs and save results."
    )
    parser.add_argument("--real", action="store_true",
                        help="Use real AIS data (default: synthetic)")
    parser.add_argument("--runs", type=int, default=20, metavar="N",
                        help="Number of evaluation passes (default: 20)")
    args = parser.parse_args()
    run_average(use_real_data=args.real, n_runs=args.runs)