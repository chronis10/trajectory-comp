"""
For each vessel in trajectories.pkl, counts how many non-overlapping
512-point windows fit in the RAW trajectory (before resampling).

Usage (from project root):
    python src/scripts/count_windows.py
    python src/scripts/count_windows.py --window 128 --input data/processed/trajectories.pkl
"""

import argparse
import pickle
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--input",  default=str(_ROOT / "data" / "processed" / "trajectories.pkl"))
    args = parser.parse_args()

    with open(args.input, "rb") as f:
        records = pickle.load(f)

    print(f"{'Vessel ID':<20} {'Raw points':>12} {'Windows':>10} {'Leftover':>10}")
    print("─" * 56)

    total_windows  = 0
    total_leftover = 0
    skipped        = 0
    vessel_windows = []

    for r in records:
        n_pts    = r["n_points"]
        windows  = n_pts // args.window
        leftover = n_pts  % args.window
        traj_id  = str(r.get("traj_id", "?"))

        if windows == 0:
            skipped += 1
            print(f"{traj_id:<20} {n_pts:>12} {'< 1':>10} {leftover:>10}  ← SKIP")
            continue

        print(f"{traj_id:<20} {n_pts:>12} {windows:>10} {leftover:>10}")
        total_windows  += windows
        total_leftover += leftover
        vessel_windows.append(windows)

    print("─" * 56)
    print(f"\nSummary")
    print(f"  Window size           : {args.window}")
    print(f"  Vessels total         : {len(records)}")
    print(f"  Vessels with 0 windows: {skipped}")
    print(f"  Vessels with ≥1 window: {len(vessel_windows)}")
    print(f"\n  Total unique windows  : {total_windows}")
    print(f"  vs current approach   : {len(records) - skipped}  (1 resampled per vessel)")
    print(f"  Multiplier            : {total_windows / max(len(vessel_windows), 1):.1f}x more examples")
    print(f"\n  Points discarded      : {total_leftover}  ({100*total_leftover / max(sum(r['n_points'] for r in records),1):.1f}%)")

    if vessel_windows:
        print(f"\n  Windows per vessel:")
        print(f"    min : {min(vessel_windows)}")
        print(f"    max : {max(vessel_windows)}")
        print(f"    mean: {np.mean(vessel_windows):.1f}")
        print(f"    std : {np.std(vessel_windows):.1f}")


if __name__ == "__main__":
    main()