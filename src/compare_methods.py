"""
compare_methods.py
------------------
Trains S seed-models per combo, evaluates each E times (random windowing).
Total cost: S trains + S*E evals per combo. Evals are fast, trains are slow.

Combos:
  vqvae_resampled, vqvae_static, lstm_resampled, lstm_static

Output layout:
  results/comparison/
    comparison_bar.png          <- bar chart across all combos
    all_results.json            <- summary of all combos
    vqvae_resampled_cm.png      <- avg confusion matrix per combo
    vqvae_resampled_summary.json
    ... (one PNG + JSON per combo, nothing else at top level)
    vqvae_resampled/            <- per-seed detail goes here
      seed_12345.json
      seed_67890.json
    vqvae_static/
      ...

Caching: if a seed folder+json already exists it is reused unless --reseed.

Usage:
    python src/compare_methods.py
    python src/compare_methods.py --seeds 3 --evals 20
    python src/compare_methods.py --seeds 3 --evals 20 --reseed
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))

from train.train_traj import train as train_vqvae
from train.train_image_cnn import train as train_cnn
from classify.image_cnn_clas import run_eval as run_eval_cnn
from train.train_lstm import load_data, train_model
from classify.traj_clas   import evaluate as eval_vqvae
from classify.lstm_clas   import run_eval

_ROOT = _SRC.parent

RESAMPLED_PKL = _ROOT / "data" / "processed" / "trajectories.pkl"
STATIC_PKL    = _ROOT / "data" / "processed" / "static_windows_128.pkl"
DYNAMIC_PKL   = _ROOT / "data" / "processed" / "dynamic_windows.pkl"
LABEL_NAMES   = ["sailing", "fishing"]

# all possible combos — filtered at runtime by --model and --window_partitioning
ALL_COMBOS = [
    ("vqvae_resampled", "vqvae", str(RESAMPLED_PKL), "resampled"),
    ("vqvae_static",    "vqvae", str(STATIC_PKL),    "static"),
    ("vqvae_dynamic",   "vqvae", str(DYNAMIC_PKL),   "dynamic"),
    ("lstm_resampled",  "lstm",  str(RESAMPLED_PKL),  "resampled"),
    ("lstm_static",     "lstm",  str(STATIC_PKL),     "static"),
    ("lstm_dynamic",    "lstm",  str(DYNAMIC_PKL),    "dynamic"),
    ("cnn_resampled",   "cnn",   str(RESAMPLED_PKL),  "resampled"),
    ("cnn_static",      "cnn",   str(STATIC_PKL),     "static"),
    ("cnn_dynamic",     "cnn",   str(DYNAMIC_PKL),    "dynamic"),
]


def filter_combos(models: list, partitionings: list) -> list:
    return [
        (name, method, pkl, part)
        for name, method, pkl, part in ALL_COMBOS
        if method in models and part in partitionings
    ]


# ── cache helpers ─────────────────────────────────────────────────────────────

def seed_cache_path(out_dir: Path, combo_name: str, seed: int) -> Path:
    return out_dir / combo_name / f"seed_{seed}.json"


def load_seed_cache(out_dir: Path, combo_name: str, seed: int):
    p = seed_cache_path(out_dir, combo_name, seed)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def save_seed_cache(out_dir: Path, combo_name: str, seed: int, f1_list, cm_list):
    p = seed_cache_path(out_dir, combo_name, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump({
            "seed":    seed,
            "f1_list": [round(float(v), 6) for v in f1_list],
            "cm_list": [[[round(float(cm[i][j]), 6) for j in range(2)]
                         for i in range(2)] for cm in cm_list],
        }, f, indent=2)


# ── outputs ───────────────────────────────────────────────────────────────────

def save_combo_summary(combo_name: str, f1_list, cm_list, out_dir: Path):
    f1_arr  = np.array(f1_list)
    cm_mean = np.mean(cm_list, axis=0)
    n       = len(f1_list)

    # confusion matrix at top level
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_mean, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(LABEL_NAMES); ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_mean[i,j]:.1%}", ha="center", va="center",
                    color="white" if cm_mean[i, j] > 0.5 else "black")
    ax.set_title(f"{combo_name}\nF1={f1_arr.mean():.3f} ± {f1_arr.std():.3f}  ({n} evals)")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_dir / f"{combo_name}_cm.png"); plt.close()

    result = {
        "name":       combo_name,
        "n_evals":    n,
        "f1_mean":    round(float(f1_arr.mean()), 6),
        "f1_std":     round(float(f1_arr.std()),  6),
        "f1_min":     round(float(f1_arr.min()),  6),
        "f1_max":     round(float(f1_arr.max()),  6),
        "f1_all":     [round(float(v), 6) for v in f1_list],
        "confusion_matrix_mean": {
            "labels": LABEL_NAMES,
            "values": [[round(float(cm_mean[i, j]), 6) for j in range(2)]
                       for i in range(2)],
        },
    }
    with open(out_dir / f"{combo_name}_summary.json", "w") as fh:
        json.dump(result, fh, indent=2)
    return result


def print_summary(results):
    sep = "═" * 68
    print(f"\n{sep}")
    print(f"  {'Combination':<25}  {'F1 mean':>8}  {'± std':>7}  {'min–max':>14}  {'evals':>6}")
    print(sep)
    for r in results:
        rng = f"{r['f1_min']:.3f}–{r['f1_max']:.3f}"
        print(f"  {r['name']:<25}  {r['f1_mean']:>8.4f}  "
              f"{r['f1_std']:>7.4f}  {rng:>14}  {r['n_evals']:>6}")
    print(sep)
    best = max(results, key=lambda r: r["f1_mean"])
    print(f"\n  ★  Best: {best['name']}  (F1={best['f1_mean']:.4f})")
    print(sep + "\n")


def save_bar_chart(results, out_dir: Path):
    names  = [r["name"] for r in results]
    means  = [r["f1_mean"] for r in results]
    stds   = [r["f1_std"]  for r in results]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, means, yerr=stds, capsize=6,
                  color=colors[:len(names)], edgecolor="black", linewidth=0.7)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{mean:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro F1")
    ax.set_title("Method × Dataset Comparison  (Macro F1, mean ± std)")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=0.8, label="random baseline")
    ax.legend()
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    path = out_dir / "comparison_bar.png"
    plt.savefig(path); plt.close()
    print(f"  Bar chart → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def run_comparison(n_seeds: int, n_evals: int, out_dir: Path, reseed: bool,
                   models: list, partitionings: list):
    out_dir.mkdir(parents=True, exist_ok=True)
    combos = filter_combos(models, partitionings)
    if not combos:
        print("No combos match the requested --model / --window_partitioning filters.")
        return

    print(f"\nSeeds per combo  : {n_seeds}")
    print(f"Evals per seed   : {n_evals}  (total evals per combo: {n_seeds * n_evals})")
    print(f"Output           : {out_dir}")
    print(f"Reseed           : {reseed}")
    print(f"Combos           : {[c[0] for c in combos]}\n")

    # pre-load fixed LSTM test sets for every pickle that appears in combos
    lstm_test = {}
    lstm_pkls = set(pkl for _, method, pkl, _ in combos if method == "lstm")
    if lstm_pkls:
        print("Pre-loading LSTM test splits...")
        for pkl in lstm_pkls:
            if not Path(pkl).exists():
                print(f"  SKIP (file not found): {pkl}")
                continue
            _, test_ds, _ = load_data(pkl)
            lstm_test[pkl] = test_ds

    all_results = []

    for combo_name, method, data_path, _ in combos:
        if not Path(data_path).exists():
            print(f"\nSKIP {combo_name} — pickle not found: {data_path}")
            continue
        print(f"\n{'─'*62}")
        print(f"  {combo_name}")
        print(f"{'─'*62}")

        # collect existing seeds from subfolder
        combo_dir  = out_dir / combo_name
        combo_dir.mkdir(parents=True, exist_ok=True)
        used_seeds = []
        if not reseed:
            for p in sorted(combo_dir.glob("seed_*.json")):
                s = int(p.stem.split("_")[1])
                used_seeds.append(s)
                print(f"  [cache] found seed={s}")

        # pick new seeds if needed
        new_seeds_needed = max(0, n_seeds - len(used_seeds))
        for _ in range(new_seeds_needed):
            s = random.randint(0, 99999)
            while s in used_seeds:
                s = random.randint(0, 99999)
            used_seeds.append(s)

        seeds_to_use = used_seeds[:n_seeds]

        all_f1, all_cm = [], []

        for seed in seeds_to_use:
            cached = None if reseed else load_seed_cache(out_dir, combo_name, seed)

            if cached:
                print(f"\n  [cache] seed={seed}  "
                      f"({len(cached['f1_list'])} evals, "
                      f"mean={np.mean(cached['f1_list']):.4f})")
                all_f1.extend(cached["f1_list"])
                all_cm.extend([np.array(cm) for cm in cached["cm_list"]])
                continue

            # ── train ────────────────────────────────────────────────────────
            print(f"\n  Training seed={seed}...")
            t0 = time.time()
            if method == "vqvae":
                model = train_vqvae(data_path=data_path, seed=seed)
            elif method == "cnn":
                model, _ = train_cnn(data_path=data_path, seed=seed)
            else:
                train_ds, _, _ = load_data(data_path)
                model = train_model(train_ds, epochs=100, seed=seed)
            print(f"  Train done in {time.time()-t0:.0f}s")

            # ── eval N times ─────────────────────────────────────────────────
            print(f"  Evaluating {n_evals} times...")
            seed_f1, seed_cm = [], []
            for e in range(n_evals):
                if method == "vqvae":
                    f1, cm_norm = eval_vqvae(
                        data_path=data_path,
                        out=str(combo_dir / f"seed_{seed}_eval{e}"),
                        model=model,
                    )
                elif method == "cnn":
                    f1, cm_norm = run_eval_cnn(model, data_path)
                else:
                    f1, cm_norm = run_eval(model, lstm_test[data_path])

                seed_f1.append(f1)
                seed_cm.append(cm_norm)
                print(f"    eval {e+1:>2}/{n_evals}  F1={f1:.4f}")

            save_seed_cache(out_dir, combo_name, seed, seed_f1, seed_cm)
            all_f1.extend(seed_f1)
            all_cm.extend(seed_cm)
            print(f"  seed={seed} done  mean={np.mean(seed_f1):.4f} ± {np.std(seed_f1):.4f}")

        result = save_combo_summary(combo_name, all_f1, all_cm, out_dir)
        all_results.append(result)
        print(f"\n  ── {combo_name} final: "
              f"F1={result['f1_mean']:.4f} ± {result['f1_std']:.4f} "
              f"over {result['n_evals']} evals ──")

    print_summary(all_results)
    save_bar_chart(all_results, out_dir)

    with open(out_dir / "all_results.json", "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"  All results → {out_dir / 'all_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",  type=int, default=3,
                        help="Number of trained models per combo (default: 3)")
    parser.add_argument("--evals",  type=int, default=20,
                        help="Eval runs per trained model (default: 20)")
    parser.add_argument("--out",    default="results/comparison",
                        help="Output directory (default: results/comparison)")
    parser.add_argument("--reseed", action="store_true",
                        help="Ignore cache and retrain everything")
    parser.add_argument("--model",  default="vqvae,lstm",
                        help="Comma-separated models to run: vqvae,lstm (default: both)")
    parser.add_argument("--window_partitioning", default="resampled,static,dynamic",
                        help="Comma-separated partitionings: resampled,static,dynamic (default: all)")
    args = parser.parse_args()
    run_comparison(
        n_seeds=args.seeds,
        n_evals=args.evals,
        out_dir=_ROOT / args.out,
        reseed=args.reseed,
        models=[m.strip() for m in args.model.split(",")],
        partitionings=[p.strip() for p in args.window_partitioning.split(",")],
    )