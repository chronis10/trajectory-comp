"""
static_windows.py
-----------------
Reads raw AIS CSV files and chops each vessel trajectory into
non-overlapping fixed-size windows of real GPS points.

No resampling. Every point in every window is a real raw GPS point.
Each window gets its own label from the majority of per-point labels.

Output pickle schema (list of dicts):
    features     : (window_size, 5) float32   [lat, lon, speed, heading, turn_rate]
    point_labels : (window_size,)   int32      per-point binary fishing label
    label        : int                         1 if majority of window points are fishing
    traj_id      : str / int
    window_idx   : int
    source       : str

Usage (from project root):
    python src/get_processed_datasets/static_windows.py
    python src/get_processed_datasets/static_windows.py --window 128
    python src/get_processed_datasets/static_windows.py --window 64 --out data/processed/static_windows_64.pkl
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

# reuse the processing helpers from resampled_windows.py
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from resampled_windows import (
    load_and_clean, split_by_trajectory, build_features
)

_ROOT         = Path(__file__).resolve().parent.parent.parent
RAW_DIR       = _ROOT / "data" / "raw"
PROCESSED_DIR = _ROOT / "data" / "processed"


def make_static_windows(traj_df: pd.DataFrame, traj_id, source: str,
                         window_size: int) -> list:
    """Chop one vessel's raw points into non-overlapping windows."""
    features     = build_features(traj_df)                          # (T, 5)
    raw_labels   = traj_df["label"].values.astype(np.int32)         # (T,)
    T            = len(features)
    n_windows    = T // window_size

    windows = []
    for i in range(n_windows):
        start       = i * window_size
        end         = start + window_size
        feat_slice  = features[start:end]           # (window_size, 5)
        label_slice = raw_labels[start:end]         # (window_size,)
        label       = int(label_slice.mean() >= 0.5)

        windows.append({
            "features":     feat_slice,
            "point_labels": label_slice,
            "label":        label,
            "traj_id":      traj_id,
            "window_idx":   i,
            "source":       source,
            "n_points":     window_size,
        })
    return windows


def process_all(raw_dir: Path, out_path: Path, window_size: int) -> list:
    csvs = sorted(raw_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    print(f"Found {len(csvs)} CSV file(s). Window size: {window_size}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_windows, skipped = [], 0

    for path in csvs:
        try:
            df = load_and_clean(path)
            for traj_df in split_by_trajectory(df):
                traj_id = traj_df["id"].iloc[0] if "id" in traj_df.columns else 0
                T       = len(traj_df)

                if T < window_size:
                    print(f"  SKIP {traj_id}: only {T} points (need {window_size})")
                    skipped += 1
                    continue

                windows = make_static_windows(traj_df, traj_id, path.name, window_size)
                all_windows.extend(windows)
                print(f"  {traj_id}: {T} pts → {len(windows)} windows")

        except Exception as e:
            import traceback
            print(f"  ERROR {path.name}: {e}")
            traceback.print_exc()
            skipped += 1

    return all_windows, skipped


def print_summary(windows: list, window_size: int, skipped: int, out_path: Path) -> None:
    n               = len(windows)
    c               = Counter(w["label"] for w in windows)
    vessel_ids      = set(w["traj_id"] for w in windows)
    wins_per_vessel = Counter(w["traj_id"] for w in windows)
    counts          = list(wins_per_vessel.values())

    print(f"\nStatic windows summary")
    print(f"  Window size           : {window_size}")
    print(f"  Total windows         : {n}")
    print(f"  Label 0 (sailing)     : {c[0]}  ({100*c[0]/max(n,1):.1f}%)")
    print(f"  Label 1 (fishing)     : {c[1]}  ({100*c[1]/max(n,1):.1f}%)")
    print(f"  Unique vessels        : {len(vessel_ids)}")
    print(f"  Skipped vessels       : {skipped}")
    print(f"  Windows/vessel  min   : {min(counts)}")
    print(f"  Windows/vessel  max   : {max(counts)}")
    print(f"  Windows/vessel  mean  : {np.mean(counts):.1f}")
    print(f"  Windows/vessel  std   : {np.std(counts):.1f}")
    print(f"  Saved to              : {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--input",  default=str(RAW_DIR),
                        help="Raw data directory (default: data/raw)")
    parser.add_argument("--out",    default=None,
                        help="Output pickle (default: data/processed/static_windows_<N>.pkl)")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else PROCESSED_DIR / f"static_windows_{args.window}.pkl"

    windows, skipped = process_all(Path(args.input), out_path, args.window)

    with open(out_path, "wb") as f:
        pickle.dump(windows, f)

    print_summary(windows, args.window, skipped, out_path)


if __name__ == "__main__":
    main() 