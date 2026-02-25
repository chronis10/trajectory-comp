"""
clas_average.py
---------------
Runs traj_clas.evaluate() N times and reports stable average performance.

Because FishingTrajectoryDataset.__getitem__ picks a random window position
on every call, a single evaluation run has variance. This script runs the
full evaluation --runs times, reads the JSON each run produces, and reports:
  - Mean +/- std macro F1
  - Element-wise averaged confusion matrix  → assets/avg_confusion_matrix.png
  - Full results                            → assets/avg_results.json

Accepts the same arguments as traj_clas.py, plus --runs.

Usage (from project root):
  python src/clas_average.py --real
  python src/clas_average.py --real --runs 30
  python src/clas_average.py --real --out fishing --runs 20
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traj_clas import evaluate

_ROOT = Path(__file__).resolve().parent.parent
ASSETS = _ROOT / "assets"


# ─────────────────────────────────────────────────────────────────────────────

def run_average(use_real_data: bool = True, out: str = "fishing", n_runs: int = 20) -> dict:
    print(f"Running {n_runs} evaluation passes (use_real={use_real_data}, out={out})...")

    f1_scores = []
    cm_values = []  # list of 2-D lists read straight from JSON

    for run in range(1, n_runs + 1):
        run_out = f"_avg_run_{run:03d}"

        # traj_clas.evaluate() saves  ASSETS/{run_out}_results.json
        evaluate(use_real_data=use_real_data, out=run_out)

        json_path = ASSETS / f"{run_out}_results.json"
        with open(json_path) as f:
            result = json.load(f)

        f1 = result["f1_macro"]
        cm = result["confusion_matrix"]["values"]  # list[list[float]]

        f1_scores.append(f1)
        cm_values.append(np.array(cm, dtype=np.float32))

        # clean up per-run files so assets/ doesn't fill up
        json_path.unlink()
        png_path = ASSETS / f"{run_out}_confusion_matrix.png"
        if png_path.exists():
            png_path.unlink()

        print(f"  Run {run:>3}/{n_runs}  F1={f1:.4f}")

    # ── Aggregate ──────────────────────────────────────────────────────────────
    label_names = result["label_names"]
    num_classes = len(label_names)

    mean_f1 = float(np.mean(f1_scores))
    std_f1 = float(np.std(f1_scores))
    mean_cm = np.mean(cm_values, axis=0)  # (num_classes, num_classes)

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

    # ── Save averaged confusion matrix image ───────────────────────────────────
    ASSETS.mkdir(parents=True, exist_ok=True)

    from sklearn.metrics import ConfusionMatrixDisplay
    disp = ConfusionMatrixDisplay(confusion_matrix=mean_cm, display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title(f"Avg Confusion Matrix ({n_runs} runs) — F1 = {mean_f1:.3f} ± {std_f1:.3f}")
    plt.tight_layout()
    img_path = ASSETS / f"{out}_avg.png"
    plt.savefig(img_path)
    plt.close()
    print(f"\nConfusion matrix saved to {img_path}")

    # ── Save final JSON ────────────────────────────────────────────────────────
    results = {
        "n_runs": n_runs,
        "label_names": label_names,
        "f1_mean": round(mean_f1, 6),
        "f1_std": round(std_f1, 6),
        "f1_min": round(min(f1_scores), 6),
        "f1_max": round(max(f1_scores), 6),
        "f1_per_run": [round(f, 6) for f in f1_scores],
        "confusion_matrix_mean": {
            "rows": label_names,
            "cols": label_names,
            "values": [
                [round(float(mean_cm[i, j]), 6) for j in range(num_classes)]
                for i in range(num_classes)
            ],
        },
    }

    json_path = ASSETS / f"{out}_avg.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results JSON saved to {json_path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Average traj_clas.evaluate() over N runs and save results."
    )
    # same flags as traj_clas.py
    parser.add_argument("--real", action="store_true",
                        help="Use real AIS data (default: synthetic)")
    parser.add_argument("--out", default="fishing",
                        help="Output prefix for saved files (default: fishing)")
    # extra flag
    parser.add_argument("--runs", type=int, default=20, metavar="N",
                        help="Number of evaluation passes (default: 20)")
    args = parser.parse_args()
    run_average(use_real_data=args.real, out=args.out, n_runs=args.runs)