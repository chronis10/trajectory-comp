"""
preprocess_to_pkl.py
====================
Preprocess the Kaggle AIS Fishing dataset into a normalised feature tensor
ready for model training.

Input
-----
CSV from:
  https://www.kaggle.com/datasets/thedevastator/detailed-labelled-fishing-trajectories-from-ais

Output
------
A .pkl file  containing:

    X        : np.ndarray (N, seq_len, 5)  float32
                 Five normalised features per timestep:
                 [lat, lon, speed_mps, heading_rad, turn_rate_rad/s]
    y        : np.ndarray (N,)             int64   (0=sailing, 1=fishing)
    labels   : list[str]                           ['sailing', 'fishing']
    feat_min : np.ndarray (5,)             float32  per-channel lower bound
    feat_max : np.ndarray (5,)             float32  per-channel upper bound
    seq_len  : int                                  timesteps per window
    n_features: int                                 always 5
    raw_X    : np.ndarray (N, seq_len, 5)  float32  un-normalised (for viz)

Window extraction
-----------------
For each unique trajectory segment:
  1. Find contiguous runs of the same activity label (fishing / sailing).
  2. Discard runs shorter than min_pts raw GPS points.
  3. Truncate runs longer than max_pts before resampling.
  4. Slide a window of seq_len points through the run with stride = seq_len/2
     (50% overlap), yielding ~2× more samples per run.
  5. Resample each window to exactly seq_len points via linear interpolation.

Label logic
-----------
  Row label contains "fishing" → class 1
  Row label contains "sailing" → class 0
  Anything else                → row skipped

Normalisation
-------------
  lat / lon              : data-driven p1/p99 to clip GPS outliers.
                           Maps the real geographic extent to [0, 1], giving
                           the decoder an equally strong gradient signal as
                           the kinematic features.  Using global ±90/±180
                           would squish trajectories into ~2% of the scale
                           and kill decoder gradients for position entirely.
  speed / heading / turn : fixed physical bounds:
                           speed  ∈ [0, 30] m/s
                           heading ∈ [−π, π] rad
                           turn   ∈ [−π/5, π/5] rad/s

Usage
-----
    python preprocess_to_pkl.py --csv path/to/ais.csv

    # Custom output and window size:
    python preprocess_to_pkl.py --csv ais.csv --out data/windows.pkl \\
        --seq_len 512 --min_pts 100 --max_pts 2500

    # Load a custom experiment config:
    python preprocess_to_pkl.py --csv ais.csv --config config/ablation.yaml
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")

from src.config import add_config_arg, load_config, ensure_output_dirs


# =============================================================================
# Geodetic helpers
# =============================================================================

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """ 
    Great-circle distance in metres between two WGS-84 points.

    Uses the haversine formula, which is numerically stable for short
    distances (unlike the cosine formula) and fast enough for GPS-frequency
    data.
    """
    R = 6_371_000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Forward azimuth (initial bearing) in radians ∈ [−π, π] from point 1
    to point 2, measured clockwise from true north.
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)
    x = np.sin(dlam) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    return np.arctan2(x, y)


# =============================================================================
# Feature engineering
# =============================================================================

MAX_SPEED     = 30.0          # m/s  — physically unreachable for fishing vessels
MAX_TURN_RATE = np.pi / 5     # rad/s — tight turn


def compute_features(
    df_win: pd.DataFrame,
    col_speed:   str | None = None,
    col_bearing: str | None = None,
    col_turn:    str | None = None,
) -> np.ndarray:
    """
    Derive the five-feature matrix for one activity window.

    Returns ndarray of shape (n_points, 5):
        [lat, lon, speed_mps, heading_rad, turn_rate_rad/s]

    Precomputed columns (col_speed, col_bearing, col_turn)
    -------------------------------------------------------
    The Kaggle CSV ships pre-computed kinematic features derived from
    AIS NMEA sentences, which are more accurate than backward-difference
    estimates from GPS positions.  When these columns are detected they
    are used directly; otherwise all three are recomputed from lat/lon/time.

    Speed  : clipped to [0, MAX_SPEED]
    Heading: converted from degrees [0, 360] to radians [−π, π]
    Turn   : if a time_gap column is present it is used to scale the
             angular difference to rad/s; otherwise the signed angle
             difference (in rad) is used directly.
    """
    lat = df_win["latitude"].values
    lon = df_win["longitude"].values
    n   = len(lat)

    # ── speed ────────────────────────────────────────────────────────────────
    if col_speed and col_speed in df_win.columns:
        speed = np.clip(df_win[col_speed].values.astype(float), 0, MAX_SPEED)
    else:
        ts    = df_win["timestamp"].astype(np.int64).values / 1e9
        speed = np.zeros(n)
        for i in range(1, n):
            dt = max(ts[i] - ts[i - 1], 1.0)
            speed[i] = min(haversine(lat[i-1], lon[i-1], lat[i], lon[i]) / dt, MAX_SPEED)
        if n > 1:
            speed[0] = speed[1]

    # ── heading ──────────────────────────────────────────────────────────────
    if col_bearing and col_bearing in df_win.columns:
        # CSV bearing is in degrees [0, 360]; wrap to [−π, π]
        heading = np.radians(df_win[col_bearing].values.astype(float))
        heading = (heading + np.pi) % (2 * np.pi) - np.pi
    else:
        ts      = df_win["timestamp"].astype(np.int64).values / 1e9
        heading = np.zeros(n)
        for i in range(1, n):
            heading[i] = bearing(lat[i-1], lon[i-1], lat[i], lon[i])
        if n > 1:
            heading[0] = heading[1]

    # ── turn rate ─────────────────────────────────────────────────────────────
    if col_turn and col_turn in df_win.columns:
        turn_deg = df_win[col_turn].values.astype(float)
        if "time_gap" in df_win.columns:
            dt_arr    = df_win["time_gap"].values.astype(float)
            dt_arr    = np.where(dt_arr <= 0, 1.0, dt_arr)
            turn_rate = np.clip(np.radians(turn_deg) / dt_arr, -MAX_TURN_RATE, MAX_TURN_RATE)
        else:
            turn_rate = np.clip(np.radians(turn_deg), -MAX_TURN_RATE, MAX_TURN_RATE)
    else:
        ts        = df_win["timestamp"].astype(np.int64).values / 1e9
        turn_rate = np.zeros(n)
        for i in range(1, n):
            dt    = max(ts[i] - ts[i - 1], 1.0)
            delta = heading[i] - heading[i - 1]
            delta = (delta + np.pi) % (2 * np.pi) - np.pi   # wrap to [−π, π]
            turn_rate[i] = np.clip(delta / dt, -MAX_TURN_RATE, MAX_TURN_RATE)
        if n > 1:
            turn_rate[0] = turn_rate[1]

    return np.stack([lat, lon, speed, heading, turn_rate], axis=1)


def resample(features: np.ndarray, seq_len: int) -> np.ndarray:
    """
    Linearly resample a variable-length feature matrix to exactly seq_len rows.

    Each channel is interpolated independently.  Preserves the shape of
    the trajectory (no smoothing) while guaranteeing a fixed-length tensor.
    """
    n = len(features)
    if n == seq_len:
        return features
    old_x = np.linspace(0, 1, n)
    new_x = np.linspace(0, 1, seq_len)
    out   = np.zeros((seq_len, features.shape[1]))
    for c in range(features.shape[1]):
        f = interp1d(old_x, features[:, c], kind="linear")
        out[:, c] = f(new_x)
    return out


# =============================================================================
# Normalisation
# =============================================================================

FEATURE_NAMES = ["lat", "lon", "speed", "heading", "turn_rate"]

# None → data-driven p1/p99 percentile bounds computed from the dataset.
# Fixed bounds for the three kinematic features are set to their physical
# maximum — the same values apply across any vessel dataset.
PHYSICAL_MINS: list[float | None] = [None,  None,  0.0,       -np.pi,   -np.pi / 5]
PHYSICAL_MAXS: list[float | None] = [None,  None,  MAX_SPEED,  np.pi,    np.pi / 5]


def normalise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-channel min-max normalisation to [0, 1].

    Returns
    -------
    X_norm   : (N, T, 5)  float32  normalised features
    feat_min : (5,)       float32  lower bound per channel (for de-norm)
    feat_max : (5,)       float32  upper bound per channel (for de-norm)
    """
    n_features = X.shape[2]
    feat_min   = np.zeros(n_features, dtype=np.float32)
    feat_max   = np.ones(n_features,  dtype=np.float32)

    for c in range(n_features):
        vals = X[:, :, c]
        if PHYSICAL_MINS[c] is None:
            # Robust percentile clipping removes GPS outliers that would
            # otherwise compress the bulk of the data into a narrow range
            lo = float(np.percentile(vals, 1))
            hi = float(np.percentile(vals, 99))
        else:
            lo = PHYSICAL_MINS[c]
            hi = PHYSICAL_MAXS[c]
        feat_min[c] = lo
        feat_max[c] = hi

    X_clipped = np.clip(X, feat_min, feat_max)
    X_norm    = (X_clipped - feat_min) / (feat_max - feat_min + 1e-8)

    print("\n      Normalisation bounds ([0,1] maps to these raw values):")
    for c, name in enumerate(FEATURE_NAMES):
        raw_lo = X[:, :, c].min()
        raw_hi = X[:, :, c].max()
        src = "data p1/p99" if PHYSICAL_MINS[c] is None else "physical"
        print(
            f"        {name:>12s}: [{feat_min[c]:.4g}, {feat_max[c]:.4g}]"
            f"  actual=[{raw_lo:.4g}, {raw_hi:.4g}]  ({src})"
        )

    return X_norm.astype(np.float32), feat_min, feat_max


# =============================================================================
# CSV column auto-detection
# =============================================================================

# Candidate column names for each logical field, checked in order.
# If none match exactly, a case-insensitive substring search is tried.
CANDIDATES: dict[str, list[str]] = {
    "lat":      ["latitude",        "lat",        "Latitude",    "LAT"],
    "lon":      ["longitude",       "lon",        "Longitude",   "LON",  "lng"],
    "time":     ["timestamp",       "time",       "Timestamp",   "TIME",
                 "datetime",        "date_time",  "t"],
    "traj":     ["trajectory_id",   "traj_id",    "mmsi",        "MMSI",
                 "vessel_id",       "id",         "ID"],
    "label":    ["label",           "Label",      "class",       "Class",
                 "fishing_state",   "activity",   "vessel_type", "type"],
    # Optional: if present these are used instead of recomputing from GPS
    "speed":    ["euc_speed",       "speed",      "Speed"],
    "bearing":  ["bearing",         "Bearing",    "heading"],
    "turn_rate":["signed_turn",     "turn_rate",  "turnrate"],
}


def find_col(df: pd.DataFrame, key: str) -> str | None:
    """
    Find the first column in df that matches any candidate name for `key`.
    Falls back to a case-insensitive substring search if no exact match.
    Returns None if nothing matches.
    """
    for c in CANDIDATES[key]:
        if c in df.columns:
            return c
    for c in df.columns:
        for cand in CANDIDATES[key]:
            if cand.lower() in c.lower():
                return c
    return None


# =============================================================================
# Label mapping
# =============================================================================

def row_label(s: str) -> int:
    """
    Map a raw activity string to a binary label.

    Returns 1 for any string containing "fishing" (e.g. "Set net fishing"),
    0 for strings containing "sailing", −1 to skip everything else.
    """
    s_lower = str(s).lower()
    if "fishing" in s_lower:
        return 1
    if "sailing" in s_lower:
        return 0
    return -1


# =============================================================================
# Window extraction
# =============================================================================

def extract_windows(grp: pd.DataFrame, min_pts: int, max_pts: int):
    """
    Yield (sub_df, label_int) for each contiguous same-label run in grp.

    grp must already have a "row_label" column with values in {0, 1, −1}.
    Runs labelled −1 (unknown activity) are skipped.
    Runs shorter than min_pts are discarded.
    Runs longer than max_pts are truncated to the first max_pts points.
    """
    labels_arr = grp["row_label"].values
    n = len(labels_arr)

    i = 0
    while i < n:
        cur_label = labels_arr[i]
        if cur_label == -1:
            i += 1
            continue

        # Extend run as long as the label does not change
        j = i + 1
        while j < n and labels_arr[j] == cur_label:
            j += 1

        if j - i >= min_pts:
            end = min(i + max_pts, j)
            yield grp.iloc[i:end], int(cur_label)

        i = j


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess AIS CSV → normalised feature tensor (.pkl)"
    )
    add_config_arg(parser)
    parser.add_argument("--csv",     required=True, help="Path to AIS CSV file")
    parser.add_argument("--out",     default=None,  help="Output .pkl path (overrides config)")
    parser.add_argument("--seq_len", type=int,   default=None)
    parser.add_argument("--min_pts", type=int,   default=None)
    parser.add_argument("--max_pts", type=int,   default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)

    # CLI overrides
    seq_len  = args.seq_len or cfg.data.seq_len
    min_pts  = args.min_pts or cfg.data.min_pts
    max_pts  = args.max_pts or cfg.data.max_pts
    stride   = int(seq_len * cfg.data.stride_frac)

    if args.out:
        out_path = args.out
    else:
        pkl_name = os.path.basename(args.csv).replace(".csv", ".pkl")
        out_path = os.path.join(cfg.paths.pickles_dir, pkl_name)

    print(f"[1/5] Loading {args.csv} …")
    df = pd.read_csv(args.csv)
    print(f"      {len(df):,} rows, columns: {list(df.columns)}")

    col_lat    = find_col(df, "lat")
    col_lon    = find_col(df, "lon")
    col_time   = find_col(df, "time")
    col_traj   = find_col(df, "traj")
    col_label  = find_col(df, "label")
    col_speed  = find_col(df, "speed")
    col_bearing = find_col(df, "bearing")
    col_turn   = find_col(df, "turn_rate")

    missing = [k for k, v in dict(lat=col_lat, lon=col_lon, time=col_time,
                                   traj=col_traj, label=col_label).items()
               if v is None]
    if missing:
        print(f"[ERROR] Could not detect columns: {missing}")
        print(f"        Available columns: {list(df.columns)}")
        sys.exit(1)

    print(
        f"[2/5] Detected columns → "
        f"lat={col_lat}, lon={col_lon}, time={col_time}, "
        f"traj={col_traj}, label={col_label}"
    )
    print(
        f"      Precomputed features → "
        f"speed={col_speed}, bearing={col_bearing}, turn_rate={col_turn}"
    )

    df = df.rename(columns={
        col_lat:   "latitude",
        col_lon:   "longitude",
        col_time:  "timestamp",
        col_traj:  "trajectory_id",
        col_label: "label",
    })

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "latitude", "longitude"])
    df = df.sort_values(["trajectory_id", "timestamp"])
    df["row_label"] = df["label"].astype(str).apply(row_label)

    raw_label_counts = df["label"].value_counts()
    print(f"[3/5] Raw label distribution (top 10):\n"
          f"      {raw_label_counts.head(10).to_dict()}")
    kept_rows = (df["row_label"] != -1).sum()
    print(
        f"      Rows mapped to fishing/sailing: {kept_rows:,} / {len(df):,}"
        f"  ({kept_rows / len(df) * 100:.1f}%)"
    )

    class_names = ["sailing", "fishing"]

    print(
        f"[4/5] Extracting sliding windows "
        f"(seq_len={seq_len}, stride={stride}, "
        f"min_pts={min_pts}, max_pts={max_pts}) …"
    )

    X_list, raw_X_list, y_list = [], [], []
    skipped    = 0
    n_ids      = df["trajectory_id"].nunique()
    id_counter = 0

    for seg_id, grp in df.groupby("trajectory_id"):
        id_counter += 1
        grp = grp.sort_values("timestamp").reset_index(drop=True)

        # Use majority label for the segment as the window label
        label_vals = grp["row_label"].values
        label_vals = label_vals[label_vals != -1]
        if len(label_vals) == 0:
            skipped += 1
            continue
        win_label = int(np.bincount(label_vals).argmax())

        n_pts = len(grp)
        if n_pts < min_pts:
            skipped += 1
            continue

        # Slide through the segment; each window gets a separate sample
        starts = range(0, max(1, n_pts - seq_len + 1), stride)
        for start in starts:
            end    = min(start + max_pts, n_pts)
            win_df = grp.iloc[start:end].reset_index(drop=True)
            if len(win_df) < min_pts:
                continue

            feat     = compute_features(win_df, col_speed, col_bearing, col_turn)
            raw_feat = resample(feat.copy(), seq_len)
            feat     = resample(feat, seq_len)

            X_list.append(feat)
            raw_X_list.append(raw_feat)
            y_list.append(win_label)

        if id_counter % 50 == 0:
            print(f"      … {id_counter}/{n_ids} segments, {len(X_list)} windows")

    if not X_list:
        print("[ERROR] No windows survived filtering.")
        sys.exit(1)

    X     = np.array(X_list,     dtype=np.float32)
    raw_X = np.array(raw_X_list, dtype=np.float32)
    y     = np.array(y_list,     dtype=np.int64)

    class_dist = {class_names[i]: int((y == i).sum()) for i in range(len(class_names))}
    print(
        f"      Total windows: {len(X)}"
        f"  (from {n_ids - skipped} segments, {skipped} skipped)"
    )
    print(f"      Class distribution: {class_dist}")

    X_norm, feat_min, feat_max = normalise(X)

    payload = {
        "X":           X_norm,
        "y":           y,
        "labels":      class_names,
        "feat_min":    feat_min,
        "feat_max":    feat_max,
        "seq_len":     seq_len,
        "n_features":  5,
        "raw_X":       X.astype(np.float32),
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    size_kb = os.path.getsize(out_path) // 1024
    print(f"[5/5] Saved → {out_path}  ({size_kb} KB)")
    print("Done ✓")


if __name__ == "__main__":
    main()