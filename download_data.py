"""
download_data.py
----------------
Downloads and prepares the Fishing Trajectories dataset from Kaggle.

Dataset: https://www.kaggle.com/datasets/thedevastator/detailed-labelled-fishing-trajectories-from-ais
  - Single CSV: 128_fishing_trajs.csv
  - 128 vessel trajectories identified by column 'id'
  - 2 classes: label=1 (fishing), label=0 (non-fishing)
  - Actual columns: id, t, longitude, latitude, x, y, signed_turn,
                    bearing, time_gap, distance_gap, euc_speed,
                    distancetoshore, label

Because the dataset already contains precomputed kinematics, we use them
directly instead of recomputing from scratch:
  latitude    → col 0  (lat)
  longitude   → col 1  (lon)
  euc_speed   → col 2  (speed)
  bearing     → col 3  (heading in degrees → converted to radians)
  signed_turn → col 4  (turn rate in degrees/s → converted to rad/s)

SETUP (run once before this script):
  1. Create a Kaggle account at https://www.kaggle.com
  2. Go to Account → API → Create New Token → downloads kaggle.json
  3. Place kaggle.json at:
       Linux/Mac:  ~/.kaggle/kaggle.json
       Windows:    C:\\Users\\<you>\\.kaggle\\kaggle.json
  4. chmod 600 ~/.kaggle/kaggle.json   (Linux/Mac only)
  5. pip install kaggle

Then run:
  python download_data.py

Output:
  data/
    raw/          <- original downloaded CSV files
    processed/    <- cleaned, feature-engineered, ready for training
      trajectories.pkl   <- list of dicts, one per trajectory
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path


# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
DATASET_SLUG  = "thedevastator/detailed-labelled-fishing-trajectories-from-ais"


# ─────────────────────────────────────────────
# Step 1: Download from Kaggle
# ─────────────────────────────────────────────
def download_kaggle(dataset_slug: str, dest_dir: Path):
    """Download a Kaggle dataset using the Kaggle API."""
    try:
        import kaggle  # noqa: F401  (triggers credential check)
    except ImportError:
        raise ImportError(
            "kaggle package not found. Run: pip install kaggle\n"
            "Then set up your API token as described at the top of this file."
        )
    except Exception as e:
        raise RuntimeError(
            f"Kaggle credentials error: {e}\n"
            "Make sure kaggle.json is in ~/.kaggle/ with chmod 600."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset: {dataset_slug}")
    os.system(
        f'kaggle datasets download -d "{dataset_slug}" -p "{dest_dir}" --unzip'
    )
    print(f"Download complete. Files in: {dest_dir}")


# ─────────────────────────────────────────────
# Step 2: Discover CSV files
# ─────────────────────────────────────────────
def find_csv_files(raw_dir: Path) -> list[Path]:
    """Recursively find all CSV files under raw_dir."""
    csvs = sorted(raw_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. "
            "Did the download complete? Check data/raw/ manually."
        )
    print(f"Found {len(csvs)} CSV file(s):")
    for f in csvs:
        print(f"  {f}")
    return csvs


# ─────────────────────────────────────────────
# Step 3: Column mapping
# ─────────────────────────────────────────────

# Maps any known column name variant -> our canonical name
COLUMN_ALIASES = {
    # position
    "lat":       "lat",
    "latitude":  "lat",
    "lon":       "lon",
    "longitude": "lon",
    # time
    "t":         "t",
    "timestamp": "t",
    "time":      "t",
    "datetime":  "t",
    "date_time": "t",
    # kinematics (precomputed in this dataset)
    "euc_speed":   "speed",
    "speed":       "speed",
    "bearing":     "heading_deg",    # degrees -> will convert to radians
    "heading":     "heading_deg",
    "signed_turn": "turn_rate_deg",  # degrees/s -> will convert to rad/s
    "turn_rate":   "turn_rate_deg",
    # trajectory id
    "id":   "id",
    "mmsi": "id",
    # label
    "label":   "label",
    "fishing": "label",
    # other columns (kept but not used as features)
    "x":               "x",
    "y":               "y",
    "distancetoshore": "distancetoshore",
    "distance_gap":    "distance_gap",
    "time_gap":        "time_gap",
}

REQUIRED_CANONICAL = {"lat", "lon", "label"}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip whitespace, and remap column names to canonical names."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})
    return df


def validate_columns(df: pd.DataFrame, filename: str):
    """Raise ValueError if any required canonical column is missing."""
    missing = REQUIRED_CANONICAL - set(df.columns)
    if missing:
        raise ValueError(
            f"{filename}: missing required columns {missing} after remapping.\n"
            f"  Available columns: {list(df.columns)}"
        )


# ─────────────────────────────────────────────
# Step 4: Load and clean the raw CSV
# ─────────────────────────────────────────────
def load_and_clean(path: Path) -> pd.DataFrame:
    """
    Load the raw CSV, remap columns, resolve the label, sort by time.
    Returns a tidy DataFrame with canonical column names.
    """
    df = pd.read_csv(path)
    df = normalise_columns(df)
    validate_columns(df, path.name)

    # ── Label ──────────────────────────────────────────────────────────────
    # Keep the raw per-point label strings as-is (e.g. '01-sailing', '02-fishing').
    # We will derive the trajectory/window-level binary label in process_all,
    # using majority vote over the window: fishing activity (contains "fishing")
    # vs sailing/transiting (contains "sailing").
    # Do NOT collapse to 0/1 here — we need the original strings for majority vote.
    raw_label = df["label"]
    df["label_raw"] = raw_label.astype(str).str.strip().str.lower()
    # Also store a per-point binary: 1 if this point is fishing activity
    df["label"] = df["label_raw"].str.contains("fishing").astype(int)

    # ── Timestamp ──────────────────────────────────────────────────────────
    if "t" in df.columns:
        parsed = pd.to_datetime(df["t"], utc=True, errors="coerce")
        if parsed.notna().sum() > len(df) * 0.5:
            df["t"] = parsed
        else:
            df["t"] = pd.to_numeric(df["t"], errors="coerce")
    else:
        df["t"] = np.arange(len(df), dtype=float)

    df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# Step 5: Split by trajectory id
# ─────────────────────────────────────────────
def split_by_trajectory(df: pd.DataFrame) -> list[pd.DataFrame]:
    """
    Group by 'id' column to produce one DataFrame per trajectory.
    If no 'id' column, treats the entire CSV as one trajectory.
    """
    if "id" not in df.columns:
        print("  No 'id' column found — treating entire CSV as one trajectory.")
        return [df]

    groups = []
    for traj_id, group in df.groupby("id", sort=True):
        group = group.copy().reset_index(drop=True)
        if "t" in group.columns:
            group = group.sort_values("t").reset_index(drop=True)
        groups.append(group)

    print(f"  Split into {len(groups)} individual trajectories by 'id'.")
    return groups


# ─────────────────────────────────────────────
# Step 6: Build (T, 5) feature array
# ─────────────────────────────────────────────
def _get_dt(traj_df: pd.DataFrame) -> np.ndarray:
    """Return per-step delta-t array in seconds. Falls back to uniform dt=1."""
    T = len(traj_df)
    if "t" in traj_df.columns:
        t_vals = traj_df["t"]
        if pd.api.types.is_datetime64_any_dtype(t_vals):
            t_sec = (t_vals - t_vals.iloc[0]).dt.total_seconds().values.astype(np.float64)
        else:
            t_sec = pd.to_numeric(t_vals, errors="coerce").fillna(0).values.astype(np.float64)
        dt = np.diff(t_sec, prepend=t_sec[0])
        dt[dt <= 0] = 1.0
    else:
        dt = np.ones(T, dtype=np.float64)
    return dt


def _compute_speed_from_pos(lats, lons, traj_df) -> np.ndarray:
    T = len(lats)
    speed = np.zeros(T, dtype=np.float64)
    dt = _get_dt(traj_df)
    for i in range(1, T):
        d = np.sqrt((lats[i] - lats[i-1])**2 + (lons[i] - lons[i-1])**2)
        speed[i] = d / max(dt[i], 1e-6)
    return speed


def _compute_heading_from_pos(lats, lons) -> np.ndarray:
    T = len(lats)
    heading = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        heading[i] = np.arctan2(lats[i] - lats[i-1], lons[i] - lons[i-1])
    return heading


def _compute_turn_rate_from_heading(heading, traj_df) -> np.ndarray:
    T = len(heading)
    turn_rate = np.zeros(T, dtype=np.float64)
    dt = _get_dt(traj_df)
    for i in range(1, T):
        dh = heading[i] - heading[i-1]
        dh = (dh + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]
        turn_rate[i] = dh / max(dt[i], 1e-6)
    return turn_rate


def build_features(traj_df: pd.DataFrame) -> np.ndarray:
    """
    Build the (T, 5) float32 feature array for one trajectory.

    Uses precomputed dataset columns when available, falls back to
    computing from raw lat/lon positions otherwise.

    Output columns:
      0: lat
      1: lon
      2: speed       (euc_speed from dataset, or computed)
      3: heading     (bearing in radians, or arctan2)
      4: turn_rate   (signed_turn in rad/s, or computed)
    """
    T = len(traj_df)
    lats = traj_df["lat"].values.astype(np.float64)
    lons = traj_df["lon"].values.astype(np.float64)

    # ── Speed ──────────────────────────────────────────────────────────────
    if "speed" in traj_df.columns and traj_df["speed"].notna().sum() > T * 0.5:
        speed = traj_df["speed"].fillna(0).values.astype(np.float64)
    else:
        speed = _compute_speed_from_pos(lats, lons, traj_df)

    # ── Heading ────────────────────────────────────────────────────────────
    if "heading_deg" in traj_df.columns and traj_df["heading_deg"].notna().sum() > T * 0.5:
        heading_raw = traj_df["heading_deg"].fillna(0).values.astype(np.float64)
        # Bearings are in degrees (0-360); convert to radians
        heading = np.deg2rad(heading_raw)
        heading = (heading + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]
    else:
        heading = _compute_heading_from_pos(lats, lons)

    # ── Turn rate ──────────────────────────────────────────────────────────
    if "turn_rate_deg" in traj_df.columns and traj_df["turn_rate_deg"].notna().sum() > T * 0.5:
        tr_raw = traj_df["turn_rate_deg"].fillna(0).values.astype(np.float64)
        # signed_turn is in degrees — convert to radians
        turn_rate = np.deg2rad(tr_raw)
    else:
        turn_rate = _compute_turn_rate_from_heading(heading, traj_df)

    features = np.stack([lats, lons, speed, heading, turn_rate], axis=1)
    return features.astype(np.float32)


# ─────────────────────────────────────────────
# Step 7: Resample to fixed length
# ─────────────────────────────────────────────
def resample_trajectory(features: np.ndarray, target_length: int = 512) -> np.ndarray:
    """
    Linearly interpolate a trajectory of arbitrary length to exactly
    target_length timesteps.

    Heading (col 3) is interpolated via unit circle to handle [-pi,pi] wraparound.
    """
    T = len(features)
    if T == target_length:
        return features

    old_idx = np.linspace(0, 1, T)
    new_idx = np.linspace(0, 1, target_length)
    n_cols  = features.shape[1]
    resampled = np.zeros((target_length, n_cols), dtype=np.float32)

    for col in range(n_cols):
        if col == 3:  # heading — unit-circle interpolation
            sin_h = np.interp(new_idx, old_idx, np.sin(features[:, col]))
            cos_h = np.interp(new_idx, old_idx, np.cos(features[:, col]))
            resampled[:, col] = np.arctan2(sin_h, cos_h).astype(np.float32)
        else:
            resampled[:, col] = np.interp(new_idx, old_idx, features[:, col]).astype(np.float32)

    return resampled


# ─────────────────────────────────────────────
# Step 8: Process all CSVs -> save pickle
# ─────────────────────────────────────────────
def process_all(raw_dir: Path, processed_dir: Path, target_length: int = 512):
    """
    Process every CSV in raw_dir into per-trajectory feature arrays.

    Output pickle: list of dicts:
      'features'  : np.ndarray shape (target_length, 5)  float32
      'label'     : int  (0 = non-fishing, 1 = fishing)
      'traj_id'   : original trajectory id
      'source'    : str  (original filename)
      'n_points'  : int  (raw GPS points before resampling)
    """
    csvs = find_csv_files(raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    records = []
    skipped = 0

    for path in csvs:
        try:
            df = load_and_clean(path)
            traj_groups = split_by_trajectory(df)

            for traj_df in traj_groups:
                traj_id = traj_df["id"].iloc[0] if "id" in traj_df.columns else 0

                if len(traj_df) < 10:
                    print(f"  SKIP traj {traj_id}: only {len(traj_df)} points (need >=10)")
                    skipped += 1
                    continue

                features = build_features(traj_df)
                features = resample_trajectory(features, target_length=target_length)
                # Window-level label: majority activity within the window.
                # Per-point label is already binary (1=fishing, 0=sailing).
                # If more than half of points in window are fishing activity -> label=1.
                label    = int(traj_df["label"].mean() >= 0.5)

                # Store per-point binary labels (resampled to same length as features)
                # so FishingTrajectoryDataset can compute correct per-window labels.
                raw_pt_labels = traj_df["label"].values.astype(np.float32)  # (orig_T,)
                point_labels = resample_trajectory(
                    raw_pt_labels.reshape(-1, 1), target_length=target_length
                )[:, 0]  # (target_length,) — interpolated probabilities
                # Threshold back to binary
                point_labels = (point_labels >= 0.5).astype(np.int32)

                records.append({
                    "features":     features,
                    "label":        label,
                    "point_labels": point_labels,
                    "traj_id":      traj_id,
                    "source":       path.name,
                    "n_points":     len(traj_df),
                })

        except Exception as e:
            import traceback
            print(f"  ERROR processing {path.name}: {e}")
            traceback.print_exc()
            skipped += 1

    out_path = processed_dir / "trajectories.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(records, f)

    label_counts = {0: 0, 1: 0}
    for r in records:
        label_counts[r["label"]] += 1

    print(f"\nProcessing complete:")
    print(f"  Trajectories saved : {len(records)}")
    print(f"  Skipped/errored    : {skipped}")
    print(f"  Class 0 (non-fish) : {label_counts[0]}")
    print(f"  Class 1 (fishing)  : {label_counts[1]}")
    print(f"  Output             : {out_path}")

    return records


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Fishing Trajectory Dataset Downloader & Processor")
    print("=" * 55)

    main_csv = RAW_DIR / "128_fishing_trajs.csv"
    if main_csv.exists():
        print(f"Raw data already present at {RAW_DIR} — skipping download.")
    else:
        download_kaggle(DATASET_SLUG, RAW_DIR)

    records = process_all(RAW_DIR, PROCESSED_DIR, target_length=512)

    if records:
        r = records[0]
        print(f"\nSample record (traj_id={r['traj_id']}):")
        print(f"  source         : {r['source']}")
        print(f"  n_points       : {r['n_points']}")
        print(f"  label          : {r['label']} ({'fishing' if r['label'] else 'non-fishing'})")
        print(f"  features shape : {r['features'].shape}")
        print(f"\n  Feature statistics (after resampling to {r['features'].shape[0]} steps):")
        names = ["lat", "lon", "speed", "heading(rad)", "turn_rate(rad/s)"]
        for i, name in enumerate(names):
            col = r['features'][:, i]
            print(f"    {name:20s}: mean={col.mean():+.4f}  std={col.std():.4f}  "
                  f"min={col.min():+.4f}  max={col.max():+.4f}")
    else:
        print("\nWARNING: No trajectories were processed. Check errors above.")


if __name__ == "__main__":
    main()