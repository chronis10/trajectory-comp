"""
Runs traj_clas.evaluate() N times and reports stable average performance.

Usage (from project root):
    python src/test/clas_average.py --data data/processed/trajectories.pkl
    python src/test/clas_average.py --data data/processed/static_windows_128.pkl --out results/static_128 --runs 20
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classify.traj_clas import evaluate

_ROOT  = Path(__file__).resolve().parent.parent.parent


def run_average(data_path: str, use_synthetic: bool, out: str, n_runs: int) -> dict:
    # resolve output directory and prefix
    p = Path(out)
    if p.is_absolute() or "/" in out or "\\" in out:
        out_dir    = p.parent
        out_prefix = p.name
    else:
        out_dir    = _ROOT / "assets"
        out_prefix = out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running {n_runs} evaluation passes...")

    f1_scores, cm_values = [], []

    for run in range(1, n_runs + 1):
        run_tag = f"_avg_run_{run:03d}"
        evaluate(data_path=data_path, use_synthetic=use_synthetic, out=str(out_dir / run_tag))

        with open(out_dir / f"{run_tag}_results.json") as f:
            result = json.load(f)

        f1_scores.append(result["f1_macro"])
        cm_values.append(np.array(result["confusion_matrix"]["values"], dtype=np.float32))

        (out_dir / f"{run_tag}_results.json").unlink()
        png = out_dir / f"{run_tag}_confusion_matrix.png"
        if png.exists(): png.unlink()

        print(f"  Run {run:>3}/{n_runs}  F1={result['f1_macro']:.4f}")

    label_names = result["label_names"]
    num_classes = len(label_names)
    mean_f1  = float(np.mean(f1_scores))
    std_f1   = float(np.std(f1_scores))
    mean_cm  = np.mean(cm_values, axis=0)

    print(f"\n{'─'*44}")
    print(f"Results over {n_runs} runs:")
    print(f"  F1 mean : {mean_f1:.4f}  std : {std_f1:.4f}")
    print(f"  F1 min  : {min(f1_scores):.4f}  max : {max(f1_scores):.4f}")

    from sklearn.metrics import ConfusionMatrixDisplay
    disp = ConfusionMatrixDisplay(confusion_matrix=mean_cm, display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title(f"Avg Confusion Matrix ({n_runs} runs) — F1 = {mean_f1:.3f} ± {std_f1:.3f}")
    plt.tight_layout()
    plt.savefig(out_dir / f"{out_prefix}_avg.png"); plt.close()

    results = {
        "n_runs": n_runs, "label_names": label_names,
        "f1_mean": round(mean_f1, 6), "f1_std": round(std_f1, 6),
        "f1_min":  round(min(f1_scores), 6), "f1_max": round(max(f1_scores), 6),
        "f1_per_run": [round(f, 6) for f in f1_scores],
        "confusion_matrix_mean": {
            "rows": label_names, "cols": label_names,
            "values": [[round(float(mean_cm[i, j]), 6) for j in range(num_classes)]
                       for i in range(num_classes)],
        },
    }
    with open(out_dir / f"{out_prefix}_avg.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results → {out_dir / out_prefix}_avg.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out",       default="fishing")
    parser.add_argument("--runs",      type=int, default=20)
    args = parser.parse_args()
    run_average(data_path=args.data, use_synthetic=args.synthetic,
                out=args.out, n_runs=args.runs)