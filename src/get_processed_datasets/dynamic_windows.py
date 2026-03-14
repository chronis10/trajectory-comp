"""
dynamic_windows.py
------------------
Chops each vessel trajectory into variable-length windows using a hybrid rule:

  1. LABEL boundary  (hard):
       if the point label changes → cut, unless we have < MIN_PTS accumulated
       (short label flips < MIN_PTS are noise → discard and advance)

  2. PATTERN boundary (soft, CUSUM on speed + turn_rate):
       if a statistically significant motion change is detected within the
       TARGET ± SLACK range → cut at the change point

  3. MAX boundary (hard):
       if we reach MAX_PTS with no cut → split into two equal halves,
       both get the same label (derived from their own point_labels majority)

Window size params (all configurable):
  MIN_PTS    = 64    discard windows shorter than this
  TARGET_PTS = 128   aim for this length
  MAX_PTS    = 192   hard ceiling before forced split

CUSUM params:
  ROLL       = 16    rolling window for mean/std estimation
  THRESHOLD  = 2.0   z-score shift to declare a pattern change

Output pickle schema — identical to static_windows_128.pkl:
    features     : (T, 5)  float32
    point_labels : (T,)    int32
    label        : int
    traj_id      : str/int
    window_idx   : int
    source       : str
    n_points     : int

Usage (from project root):
    python src/get_processed_datasets/dynamic_windows.py
    python src/get_processed_datasets/dynamic_windows.py --min 64 --target 128 --max 192
    python src/get_processed_datasets/dynamic_windows.py --out data/processed/dynamic_windows.pkl
"""

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resampled_windows import load_and_clean, split_by_trajectory, build_features

_ROOT         = Path(__file__).resolve().parent.parent.parent
RAW_DIR       = _ROOT / "data" / "raw"
PROCESSED_DIR = _ROOT / "data" / "processed"

# ── defaults ──────────────────────────────────────────────────────────────────
MIN_PTS    = 64
TARGET_PTS = 128
MAX_PTS    = 192
ROLL       = 16    # rolling window for CUSUM baseline
THRESHOLD  = 2.0   # z-score threshold for pattern change


# ── CUSUM pattern-change detector ─────────────────────────────────────────────

def _cusum_signal(features: np.ndarray, start: int, end: int,
                  roll: int, threshold: float) -> int:
    """
    Run CUSUM on speed (col 2) and turn_rate (col 4) over features[start:end].
    Returns the index (relative to `start`) of the first detected change,
    or -1 if no change found.

    Method:
      - Use the first `roll` points as baseline (mean, std)
      - For each subsequent point compute z-score vs baseline
      - Accumulate CUSUM statistic; reset on sign change
      - Declare change when |cusum| > threshold * sqrt(window_length)
    """
    seg = features[start:end]
    N   = len(seg)
    if N < roll * 2:
        return -1

    for col in [2, 4]:   # speed, turn_rate
        x       = seg[:, col].astype(np.float64)
        base_m  = x[:roll].mean()
        base_s  = x[:roll].std() + 1e-8
        cusum_p = 0.0
        cusum_n = 0.0
        limit   = threshold * np.sqrt(N)

        for i in range(roll, N):
            z        = (x[i] - base_m) / base_s
            cusum_p  = max(0.0, cusum_p + z - 0.5)
            cusum_n  = min(0.0, cusum_n + z + 0.5)
            if cusum_p > limit or cusum_n < -limit:
                return i   # change detected at this relative index

    return -1


# ── window builder ─────────────────────────────────────────────────────────────

def make_dynamic_windows(traj_df: pd.DataFrame, traj_id, source: str,
                          min_pts: int, target_pts: int, max_pts: int,
                          roll: int, threshold: float) -> list:
    """
    Segment one vessel trajectory into variable-length windows.
    Returns list of window dicts.
    """
    features   = build_features(traj_df)                      # (T, 5)
    pt_labels  = traj_df["label"].values.astype(np.int32)     # (T,)
    T          = len(features)

    windows    = []
    win_idx    = 0
    pos        = 0

    while pos < T:
        remaining = T - pos
        if remaining < min_pts:
            break   # not enough points left for a valid window

        seg_start = pos
        cut_at    = None

        # scan forward up to MAX_PTS
        for i in range(1, min(max_pts, remaining) + 1):
            abs_i = pos + i

            # ── RULE 1: label boundary ────────────────────────────────────────
            if abs_i < T and pt_labels[abs_i] != pt_labels[abs_i - 1]:
                if i < min_pts:
                    # noise — discard accumulated points, jump to after the flip
                    pos = abs_i
                    cut_at = None
                    break
                else:
                    cut_at = i
                    break

            # ── RULE 2: pattern boundary (only check within target range) ─────
            if min_pts <= i <= target_pts:
                cp = _cusum_signal(features, seg_start, seg_start + i,
                                   roll, threshold)
                if cp != -1 and cp >= min_pts:
                    cut_at = cp
                    break

            # ── RULE 3: hard max → split ──────────────────────────────────────
            if i == max_pts:
                mid = max_pts // 2
                for half_start, half_len in [(0, mid), (mid, max_pts - mid)]:
                    s = seg_start + half_start
                    e = s + half_len
                    if half_len < min_pts or e > T:
                        continue
                    feat_sl  = features[s:e].astype(np.float32)
                    lbl_sl   = pt_labels[s:e]
                    lbl      = int(lbl_sl.mean() >= 0.5)
                    windows.append({
                        "features":     feat_sl,
                        "point_labels": lbl_sl,
                        "label":        lbl,
                        "traj_id":      traj_id,
                        "window_idx":   win_idx,
                        "source":       source,
                        "n_points":     half_len,
                    })
                    win_idx += 1
                pos    = seg_start + max_pts
                cut_at = None
                break

        if cut_at is None:
            # either noise-skip happened (pos already advanced) or max split done
            if pos == seg_start:
                # no rule fired and no advance — shouldn't happen, but guard
                pos += min_pts
            continue

        # emit window [seg_start : seg_start + cut_at]
        end      = seg_start + cut_at
        feat_sl  = features[seg_start:end].astype(np.float32)
        lbl_sl   = pt_labels[seg_start:end]
        lbl      = int(lbl_sl.mean() >= 0.5)

        windows.append({
            "features":     feat_sl,
            "point_labels": lbl_sl,
            "label":        lbl,
            "traj_id":      traj_id,
            "window_idx":   win_idx,
            "source":       source,
            "n_points":     cut_at,
        })
        win_idx += 1
        pos      = end

    return windows


# ── process all CSVs ──────────────────────────────────────────────────────────

def process_all(raw_dir: Path, out_path: Path,
                min_pts, target_pts, max_pts, roll, threshold):
    csvs = sorted(raw_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    print(f"Found {len(csvs)} CSV file(s)")
    print(f"Window params: min={min_pts}  target={target_pts}  max={max_pts}")
    print(f"CUSUM params:  roll={roll}  threshold={threshold}\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_windows, skipped = [], 0

    for path in csvs:
        try:
            df = load_and_clean(path)
            for traj_df in split_by_trajectory(df):
                traj_id = traj_df["id"].iloc[0] if "id" in traj_df.columns else 0
                T       = len(traj_df)

                if T < min_pts:
                    print(f"  SKIP {traj_id}: only {T} points")
                    skipped += 1
                    continue

                windows = make_dynamic_windows(
                    traj_df, traj_id, path.name,
                    min_pts, target_pts, max_pts, roll, threshold)
                all_windows.extend(windows)
                sizes = [w["n_points"] for w in windows]
                print(f"  {traj_id}: {T} pts → {len(windows)} windows  "
                      f"(min={min(sizes) if sizes else 0}  "
                      f"max={max(sizes) if sizes else 0}  "
                      f"mean={np.mean(sizes):.0f})")

        except Exception as e:
            import traceback
            print(f"  ERROR {path.name}: {e}")
            traceback.print_exc()
            skipped += 1

    return all_windows, skipped


def print_summary(windows, skipped, out_path):
    n      = len(windows)
    c      = Counter(w["label"] for w in windows)
    sizes  = [w["n_points"] for w in windows]
    vessels = set(w["traj_id"] for w in windows)
    wpv    = Counter(w["traj_id"] for w in windows)
    counts = list(wpv.values())

    print(f"\nDynamic windows summary")
    print(f"  Total windows         : {n}")
    print(f"  Label 0 (sailing)     : {c[0]}  ({100*c[0]/max(n,1):.1f}%)")
    print(f"  Label 1 (fishing)     : {c[1]}  ({100*c[1]/max(n,1):.1f}%)")
    print(f"  Window size  min      : {min(sizes)}")
    print(f"  Window size  max      : {max(sizes)}")
    print(f"  Window size  mean     : {np.mean(sizes):.1f}")
    print(f"  Window size  std      : {np.std(sizes):.1f}")
    print(f"  Unique vessels        : {len(vessels)}")
    print(f"  Skipped vessels       : {skipped}")
    print(f"  Windows/vessel  min   : {min(counts)}")
    print(f"  Windows/vessel  max   : {max(counts)}")
    print(f"  Windows/vessel  mean  : {np.mean(counts):.1f}")
    print(f"  Saved to              : {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min",       type=int,   default=MIN_PTS)
    parser.add_argument("--target",    type=int,   default=TARGET_PTS)
    parser.add_argument("--max",       type=int,   default=MAX_PTS)
    parser.add_argument("--roll",      type=int,   default=ROLL)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--input",     default=str(RAW_DIR))
    parser.add_argument("--out",       default=None)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else PROCESSED_DIR / "dynamic_windows.pkl"

    windows, skipped = process_all(
        Path(args.input), out_path,
        args.min, args.target, args.max, args.roll, args.threshold)

    with open(out_path, "wb") as f:
        pickle.dump(windows, f)

    print_summary(windows, skipped, out_path)


if __name__ == "__main__":
    main()