"""
Script 1: Preprocess AIS Fishing Dataset → trajectories.pkl
============================================================
Input : CSV from https://www.kaggle.com/datasets/thedevastator/detailed-labelled-fishing-trajectories-from-ais
Output: trajectories.pkl  – dict with keys
            'X'      : np.ndarray (N, SEQ_LEN, 5)   – [lat, lon, speed, heading, turn_rate]
            'y'      : np.ndarray (N,)               – 0/1 labels  (0=sailing, 1=fishing)
            'labels' : list of str                   – ['sailing', 'fishing']

Label logic (per row):
    'fishing' label contains "fishing" → class 1
    'sailing' label contains "sailing" → class 0
    anything else                      → row skipped

Window extraction (per trajectory):
    Within each trajectory, find contiguous runs of the same label.
    Windows with < MIN_PTS points  → discard
    Windows with > MAX_PTS points  → truncate to first MAX_PTS points
    Each surviving window is resampled to SEQ_LEN points.

This gives many more labelled samples and avoids the error of assigning
one label to an entire trajectory that may switch activity mid-voyage.

Usage
-----
python preprocess_to_pkl.py --csv <path_to_csv> --out trajectories.pkl \
       --seq_len 512 --min_pts 100 --max_pts 2500
"""

import argparse
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")

# ── Haversine distance (metres) ───────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)
    x = np.sin(dlam) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    return np.arctan2(x, y)


# ── Per-window feature engineering ───────────────────────────────────────────

def compute_features(df_win: pd.DataFrame,
                     col_speed=None, col_bearing=None, col_turn=None) -> np.ndarray:
    """
    Returns ndarray of shape (n_points, 5):
        [lat, lon, speed_mps, heading_rad, turn_rate_rad_per_s]

    If col_speed / col_bearing / col_turn are provided (detected from CSV),
    uses those precomputed values directly — more accurate than recomputing
    from lat/lon differences.  Falls back to recomputation otherwise.
    """
    MAX_SPEED     = 30.0
    MAX_TURN_RATE = np.pi / 5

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
            dt = max(ts[i] - ts[i-1], 1.0)
            speed[i] = min(haversine(lat[i-1], lon[i-1], lat[i], lon[i]) / dt, MAX_SPEED)
        if n > 1: speed[0] = speed[1]

    # ── heading (bearing) ────────────────────────────────────────────────────
    if col_bearing and col_bearing in df_win.columns:
        # CSV bearing is in degrees [0, 360] → convert to radians [-π, π]
        bearing_deg = df_win[col_bearing].values.astype(float)
        heading = np.radians(bearing_deg)
        heading = (heading + np.pi) % (2 * np.pi) - np.pi   # wrap to [-π, π]
    else:
        ts      = df_win["timestamp"].astype(np.int64).values / 1e9
        heading = np.zeros(n)
        for i in range(1, n):
            heading[i] = bearing(lat[i-1], lon[i-1], lat[i], lon[i])
        if n > 1: heading[0] = heading[1]

    # ── turn rate ────────────────────────────────────────────────────────────
    if col_turn and col_turn in df_win.columns:
        # CSV signed_turn is in degrees → convert to rad/s using time_gap
        turn_deg = df_win[col_turn].values.astype(float)
        if "time_gap" in df_win.columns:
            dt_arr   = df_win["time_gap"].values.astype(float)
            dt_arr   = np.where(dt_arr <= 0, 1.0, dt_arr)
            turn_rate = np.clip(np.radians(turn_deg) / dt_arr, -MAX_TURN_RATE, MAX_TURN_RATE)
        else:
            turn_rate = np.clip(np.radians(turn_deg), -MAX_TURN_RATE, MAX_TURN_RATE)
    else:
        ts        = df_win["timestamp"].astype(np.int64).values / 1e9
        turn_rate = np.zeros(n)
        for i in range(1, n):
            dt    = max(ts[i] - ts[i-1], 1.0)
            delta = heading[i] - heading[i-1]
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
            turn_rate[i] = np.clip(delta / dt, -MAX_TURN_RATE, MAX_TURN_RATE)
        if n > 1: turn_rate[0] = turn_rate[1]

    return np.stack([lat, lon, speed, heading, turn_rate], axis=1)  # (n, 5)


# ── Resample to fixed length ──────────────────────────────────────────────────

def resample(features: np.ndarray, seq_len: int) -> np.ndarray:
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


# ── Normalise feature matrix → [0, 1] per channel ────────────────────────────

FEATURE_NAMES = ["lat", "lon", "speed", "heading", "turn_rate"]

# Physical bounds for kinematic features.
# lat/lon use None → computed from the actual data so the full [0,1] range
# maps to the real geographic extent of the dataset, not the whole globe.
# If lat spans only 3 degrees in the data, those 3 degrees fill [0,1] fully,
# giving the decoder an equally strong gradient signal as speed/heading.
PHYSICAL_MINS = [None,  None,  0.0,   -np.pi,   -np.pi/5]
PHYSICAL_MAXS = [None,  None,  30.0,   np.pi,    np.pi/5 ]


def normalise(X: np.ndarray):
    """
    Per-channel min-max normalisation to [0, 1].

    lat / lon   : bounds computed from the dataset (p1/p99 percentile to
                  clip GPS outliers), so the full [0,1] range covers the real
                  geographic area.  Critical: using global +-90/+-180 would
                  squish trajectories into ~2% of the scale and kill the
                  decoder gradient for lat/lon entirely.

    speed / heading / turn_rate : fixed physical bounds, stable across datasets.

    Returns (X_norm, feat_min, feat_max) saved to PKL for de-normalisation.
    """
    n_features = X.shape[2]
    feat_min   = np.zeros(n_features, dtype=np.float32)
    feat_max   = np.ones (n_features, dtype=np.float32)

    for c in range(n_features):
        vals = X[:, :, c]
        if PHYSICAL_MINS[c] is None:
            # data-driven: p1/p99 robust against GPS outliers
            lo = float(np.percentile(vals, 1))
            hi = float(np.percentile(vals, 99))
        else:
            lo = PHYSICAL_MINS[c]
            hi = PHYSICAL_MAXS[c]
        feat_min[c] = lo
        feat_max[c] = hi

    X_clipped = np.clip(X, feat_min, feat_max)
    X_norm    = (X_clipped - feat_min) / (feat_max - feat_min + 1e-8)

    print(f"\n      Normalisation bounds ([0,1] maps to these raw values):")
    for c, name in enumerate(FEATURE_NAMES):
        raw_lo = X[:, :, c].min()
        raw_hi = X[:, :, c].max()
        src = "data p1/p99" if PHYSICAL_MINS[c] is None else "physical"
        print(f"        {name:>12s}: [{feat_min[c]:.4g}, {feat_max[c]:.4g}]  "
              f"actual=[{raw_lo:.4g}, {raw_hi:.4g}]  ({src})")

    return X_norm.astype(np.float32), feat_min, feat_max


# ── Column auto-detection ─────────────────────────────────────────────────────

CANDIDATES = {
    "lat":   ["latitude", "lat", "Latitude", "LAT"],
    "lon":   ["longitude", "lon", "Longitude", "LON", "lng"],
    "time":  ["timestamp", "time", "Timestamp", "TIME", "datetime", "date_time", "t"],
    "traj":  ["trajectory_id", "traj_id", "mmsi", "MMSI", "vessel_id", "id", "ID"],
    "label": ["label", "Label", "class", "Class", "fishing_state",
              "activity", "vessel_type", "type"],
    # optional precomputed feature columns (used if present, skips recomputation)
    "speed":      ["euc_speed", "speed", "Speed"],
    "bearing":    ["bearing", "Bearing", "heading"],
    "turn_rate":  ["signed_turn", "turn_rate", "turnrate"],
}


def find_col(df, key):
    for c in CANDIDATES[key]:
        if c in df.columns:
            return c
    for c in df.columns:
        for cand in CANDIDATES[key]:
            if cand.lower() in c.lower():
                return c
    return None


# ── Row-level label mapping ───────────────────────────────────────────────────

def row_label(s: str):
    """
    Returns 1 for fishing, 0 for sailing, -1 to skip.
    Checks substrings so it works for 'Fishing', 'Set net fishing', etc.
    """
    s_lower = str(s).lower()
    if "fishing" in s_lower:
        return 1
    if "sailing" in s_lower:
        return 0
    return -1  # skip rows with other activity types


# ── Contiguous window extraction ──────────────────────────────────────────────

def extract_windows(grp: pd.DataFrame, min_pts: int, max_pts: int):
    """
    grp: sorted DataFrame for one trajectory, already has 'row_label' column.
    Yields (sub_df, label_int) for each contiguous same-label window that
    passes the min_pts filter (after optional max_pts truncation).
    """
    labels_arr = grp["row_label"].values
    n = len(labels_arr)

    i = 0
    while i < n:
        cur_label = labels_arr[i]
        if cur_label == -1:
            i += 1
            continue

        # extend run of same label
        j = i + 1
        while j < n and labels_arr[j] == cur_label:
            j += 1

        window_len = j - i
        if window_len >= min_pts:
            end = min(i + max_pts, j)          # truncate if too long
            yield grp.iloc[i:end], int(cur_label)

        i = j


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",     required=True,  help="Path to AIS CSV file")
    parser.add_argument("--out",     default="trajectories.pkl")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--min_pts", type=int, default=100,
                        help="Discard windows shorter than this")
    parser.add_argument("--max_pts", type=int, default=2500,
                        help="Truncate windows longer than this")
    args = parser.parse_args()

    print(f"[1/5] Loading {args.csv} …")
    df = pd.read_csv(args.csv)
    print(f"      {len(df):,} rows, columns: {list(df.columns)}")

    # ── detect columns
    col_lat   = find_col(df, "lat")
    col_lon   = find_col(df, "lon")
    col_time  = find_col(df, "time")
    col_traj  = find_col(df, "traj")
    col_label = find_col(df, "label")
    # optional precomputed features
    col_speed   = find_col(df, "speed")
    col_bearing = find_col(df, "bearing")
    col_turn    = find_col(df, "turn_rate")

    missing = [k for k, v in dict(lat=col_lat, lon=col_lon, time=col_time,
                                   traj=col_traj, label=col_label).items() if v is None]
    if missing:
        print(f"[ERROR] Could not detect columns: {missing}")
        print("        Available columns:", list(df.columns))
        sys.exit(1)

    print(f"[2/5] Detected columns → lat={col_lat}, lon={col_lon}, "
          f"time={col_time}, traj={col_traj}, label={col_label}")
    print(f"      Precomputed features → speed={col_speed}, "
          f"bearing={col_bearing}, turn_rate={col_turn}")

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

    # ── row-level binary labels
    df["row_label"] = df["label"].astype(str).apply(row_label)

    raw_label_counts = df["label"].value_counts()
    print(f"[3/5] Raw label distribution (top 10):\n"
          f"      {raw_label_counts.head(10).to_dict()}")

    kept_rows = (df["row_label"] != -1).sum()
    print(f"      Rows mapped to fishing/sailing: {kept_rows:,} / {len(df):,}  "
          f"({kept_rows/len(df)*100:.1f}%)")

    class_names = ["sailing", "fishing"]   # index 0 / 1

    # ── sliding window extraction within each pre-segmented id
    # Each id (e.g. '211477000-3') is one clean activity segment with thousands
    # of points and a consistent label. We slide a window of seq_len points
    # through it with a given stride to generate many training samples.
    # stride = seq_len // 2 → 50% overlap, gives ~2x samples per segment length
    stride = args.seq_len // 2

    print(f"[4/5] Extracting sliding windows from pre-segmented ids "
          f"(window={args.seq_len}, stride={stride}, "
          f"min_pts={args.min_pts}, max_pts={args.max_pts}) …")

    X_list, raw_X_list, y_list = [], [], []
    skipped    = 0
    n_ids      = df["trajectory_id"].nunique()
    id_counter = 0

    for seg_id, grp in df.groupby("trajectory_id"):
        id_counter += 1
        grp = grp.sort_values("timestamp").reset_index(drop=True)

        # Majority label for this segment
        label_vals = grp["row_label"].values
        label_vals = label_vals[label_vals != -1]
        if len(label_vals) == 0:
            skipped += 1
            continue
        win_label = int(np.bincount(label_vals).argmax())

        n_pts = len(grp)
        if n_pts < args.min_pts:
            skipped += 1
            continue

        # Slide windows through the segment
        starts = range(0, max(1, n_pts - args.seq_len + 1), stride)
        for start in starts:
            end     = min(start + args.max_pts, n_pts)   # cap at max_pts raw pts
            win_df  = grp.iloc[start:end].reset_index(drop=True)
            if len(win_df) < args.min_pts:
                continue

            feat     = compute_features(win_df, col_speed, col_bearing, col_turn)
            raw_feat = resample(feat.copy(), args.seq_len)
            feat     = resample(feat,        args.seq_len)

            X_list.append(feat)
            raw_X_list.append(raw_feat)
            y_list.append(win_label)

        if id_counter % 50 == 0:
            print(f"      … {id_counter}/{n_ids} segments, {len(X_list)} windows so far")

    if not X_list:
        print("[ERROR] No windows survived filtering.")
        sys.exit(1)

    X     = np.array(X_list,     dtype=np.float32)
    raw_X = np.array(raw_X_list, dtype=np.float32)
    y     = np.array(y_list,     dtype=np.int64)

    class_dist = {class_names[i]: int((y == i).sum()) for i in range(len(class_names))}
    print(f"      Total windows: {len(X)}  (from {n_ids - skipped} segments, skipped {skipped})")
    print(f"      Class distribution: {class_dist}")

    # ── normalise (prints bounds automatically)
    X_norm, feat_min, feat_max = normalise(X)

    # ── save
    payload = {
        "X":          X_norm,
        "y":          y,
        "labels":     class_names,
        "feat_min":   feat_min,
        "feat_max":   feat_max,
        "seq_len":    args.seq_len,
        "n_features": 5,
        "raw_X":      X.astype(np.float32),   # un-normalised (for visualisation)
    }

    with open(args.out, "wb") as f:
        pickle.dump(payload, f)

    print(f"[5/5] Saved → {args.out}  ({os.path.getsize(args.out)//1024} KB)")
    print("Done ✓")


if __name__ == "__main__":
    main()