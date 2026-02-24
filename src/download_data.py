"""
download_data.py
----------------
Downloads and prepares the Fishing Trajectories dataset from Kaggle.

Dataset: https://www.kaggle.com/datasets/thedevastator/detailed-labelled-fishing-trajectories-from-ais
  - Single CSV: 128_fishing_trajs.csv
  - 123 vessel trajectories identified by column 'id'
  - Per-point activity labels: '01-sailing', '02-fishing', '03-sailing',
                                '04-fishing', '05-sailing'

Label encoding:
  Per point  : 1 if "fishing" in label string, else 0
  Per window : 1 if majority of points in that window are fishing, else 0

Feature array per trajectory: (512, 5) float32
  col 0: lat
  col 1: lon
  col 2: speed        (euc_speed, m/s — precomputed in dataset)
  col 3: heading      (bearing degrees → radians, wrapped to [-π, π])
  col 4: turn_rate    (signed_turn degrees → radians)

Run from project root:
  python src/download_data.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# ── Paths (relative to this file → project root) ─────────────────────────────
_SRC_DIR      = Path(__file__).resolve().parent
_ROOT_DIR     = _SRC_DIR.parent
RAW_DIR       = _ROOT_DIR / "data" / "raw"
PROCESSED_DIR = _ROOT_DIR / "data" / "processed"
DATASET_SLUG  = "thedevastator/detailed-labelled-fishing-trajectories-from-ais"

# ── Column aliases ────────────────────────────────────────────────────────────
COLUMN_ALIASES = {
    "lat": "lat",       "latitude":  "lat",
    "lon": "lon",       "longitude": "lon",
    "t": "t",           "timestamp": "t",   "time": "t",
    "datetime": "t",    "date_time": "t",
    "euc_speed": "speed", "speed": "speed",
    "bearing":     "heading_deg",
    "heading":     "heading_deg",
    "signed_turn": "turn_rate_deg",
    "turn_rate":   "turn_rate_deg",
    "id": "id",         "mmsi": "id",
    "label": "label",   "fishing": "label",
    "x": "x",           "y": "y",
    "distancetoshore": "distancetoshore",
    "distance_gap": "distance_gap",
    "time_gap": "time_gap",
}

REQUIRED_CANONICAL = {"lat", "lon", "label"}


# ─────────────────────────────────────────────
# Step 1 – Download
# ─────────────────────────────────────────────
def download_kaggle(dataset_slug: str, dest_dir: Path) -> None:
    try:
        import kaggle  # noqa: F401
    except ImportError:
        raise ImportError("Run: pip install kaggle  and set up ~/.kaggle/kaggle.json")
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {dataset_slug}")
    os.system(f'kaggle datasets download -d "{dataset_slug}" -p "{dest_dir}" --unzip')
    print(f"Done. Files in: {dest_dir}")


# ─────────────────────────────────────────────
# Step 2 – Find CSV files
# ─────────────────────────────────────────────
def find_csv_files(raw_dir: Path) -> list[Path]:
    csvs = sorted(raw_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}.")
    print(f"Found {len(csvs)} CSV file(s):")
    for f in csvs:
        print(f"  {f}")
    return csvs


# ─────────────────────────────────────────────
# Step 3 – Column normalisation
# ─────────────────────────────────────────────
def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})
    return df


def validate_columns(df: pd.DataFrame, filename: str) -> None:
    missing = REQUIRED_CANONICAL - set(df.columns)
    if missing:
        raise ValueError(
            f"{filename}: missing {missing} after remapping. Got: {list(df.columns)}"
        )


# ─────────────────────────────────────────────
# Step 4 – Load and clean one CSV
# ─────────────────────────────────────────────
def load_and_clean(path: Path) -> pd.DataFrame:
    """
    Load raw CSV, remap columns, derive per-point binary label.
      label_raw : original string  ('01-sailing', '02-fishing', …)
      label     : 1 if "fishing" in label_raw else 0
    """
    df = pd.read_csv(path)
    df = normalise_columns(df)
    validate_columns(df, path.name)

    # Per-point binary label
    df["label_raw"] = df["label"].astype(str).str.strip().str.lower()
    df["label"]     = df["label_raw"].str.contains("fishing").astype(int)

    # Timestamp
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
# Step 5 – Split by trajectory id
# ─────────────────────────────────────────────
def split_by_trajectory(df: pd.DataFrame) -> list[pd.DataFrame]:
    if "id" not in df.columns:
        print("  No 'id' column — treating entire CSV as one trajectory.")
        return [df]
    groups = []
    for _, group in df.groupby("id", sort=True):
        group = group.copy().sort_values("t").reset_index(drop=True)
        groups.append(group)
    print(f"  Split into {len(groups)} trajectories by 'id'.")
    return groups


# ─────────────────────────────────────────────
# Step 6 – Build (T, 5) feature array
# ─────────────────────────────────────────────
def _get_dt(traj_df: pd.DataFrame) -> np.ndarray:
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


def _compute_speed(lats, lons, traj_df) -> np.ndarray:
    T, speed, dt = len(lats), np.zeros(len(lats)), _get_dt(traj_df)
    for i in range(1, T):
        speed[i] = np.sqrt((lats[i]-lats[i-1])**2 + (lons[i]-lons[i-1])**2) / max(dt[i], 1e-6)
    return speed


def _compute_heading(lats, lons) -> np.ndarray:
    T, h = len(lats), np.zeros(len(lats))
    for i in range(1, T):
        h[i] = np.arctan2(lats[i]-lats[i-1], lons[i]-lons[i-1])
    return h


def _compute_turn_rate(heading, traj_df) -> np.ndarray:
    T, tr, dt = len(heading), np.zeros(len(heading)), _get_dt(traj_df)
    for i in range(1, T):
        dh = (heading[i] - heading[i-1] + np.pi) % (2*np.pi) - np.pi
        tr[i] = dh / max(dt[i], 1e-6)
    return tr


def build_features(traj_df: pd.DataFrame) -> np.ndarray:
    """
    Returns (T, 5) float32: [lat, lon, speed, heading_rad, turn_rate_rad].
    Uses precomputed dataset columns when present, falls back to computing
    from raw positions otherwise.
    """
    T    = len(traj_df)
    lats = traj_df["lat"].values.astype(np.float64)
    lons = traj_df["lon"].values.astype(np.float64)

    speed = (traj_df["speed"].fillna(0).values.astype(np.float64)
             if "speed" in traj_df.columns and traj_df["speed"].notna().sum() > T * 0.5
             else _compute_speed(lats, lons, traj_df))

    if "heading_deg" in traj_df.columns and traj_df["heading_deg"].notna().sum() > T * 0.5:
        heading = np.deg2rad(traj_df["heading_deg"].fillna(0).values.astype(np.float64))
        heading = (heading + np.pi) % (2*np.pi) - np.pi
    else:
        heading = _compute_heading(lats, lons)

    turn_rate = (np.deg2rad(traj_df["turn_rate_deg"].fillna(0).values.astype(np.float64))
                 if "turn_rate_deg" in traj_df.columns and traj_df["turn_rate_deg"].notna().sum() > T * 0.5
                 else _compute_turn_rate(heading, traj_df))

    return np.stack([lats, lons, speed, heading, turn_rate], axis=1).astype(np.float32)


# ─────────────────────────────────────────────
# Step 7 – Resample to fixed length
# ─────────────────────────────────────────────
def resample_trajectory(features: np.ndarray, target_length: int = 512) -> np.ndarray:
    """
    Up/downsample trajectory to exactly target_length timesteps.
    Heading column (index 3) uses unit-circle interpolation to handle
    the [-π, π] wraparound; all other columns use linear interpolation.
    """
    T = len(features)
    if T == target_length:
        return features

    old_idx   = np.linspace(0, 1, T)
    new_idx   = np.linspace(0, 1, target_length)
    n_cols    = features.shape[1]
    resampled = np.zeros((target_length, n_cols), dtype=np.float32)

    for col in range(n_cols):
        if col == 3:
            sin_h = np.interp(new_idx, old_idx, np.sin(features[:, col]))
            cos_h = np.interp(new_idx, old_idx, np.cos(features[:, col]))
            resampled[:, col] = np.arctan2(sin_h, cos_h).astype(np.float32)
        else:
            resampled[:, col] = np.interp(new_idx, old_idx, features[:, col]).astype(np.float32)

    return resampled


# ─────────────────────────────────────────────
# Step 8 – Process all CSVs → pickle
# ─────────────────────────────────────────────
def process_all(raw_dir: Path, processed_dir: Path, target_length: int = 512) -> list[dict]:
    """
    Process every CSV → per-trajectory dicts → save as pickle.

    Each dict contains:
      features     : (target_length, 5) float32
      point_labels : (target_length,)   int32    per-point binary fishing label
      label        : int                1 if majority of trajectory points are fishing
      traj_id      : str / int
      source       : str                original filename
      n_points     : int                raw GPS point count before resampling
    """
    csvs = find_csv_files(raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    records, skipped = [], 0

    for path in csvs:
        try:
            df          = load_and_clean(path)
            traj_groups = split_by_trajectory(df)

            for traj_df in traj_groups:
                traj_id = traj_df["id"].iloc[0] if "id" in traj_df.columns else 0

                if len(traj_df) < 10:
                    print(f"  SKIP {traj_id}: only {len(traj_df)} points")
                    skipped += 1
                    continue

                features = resample_trajectory(build_features(traj_df), target_length)

                raw_pt       = traj_df["label"].values.astype(np.float32)
                pt_resampled = resample_trajectory(raw_pt.reshape(-1, 1), target_length)[:, 0]
                point_labels = (pt_resampled >= 0.5).astype(np.int32)

                label = int(traj_df["label"].mean() >= 0.5)

                records.append({
                    "features":     features,
                    "point_labels": point_labels,
                    "label":        label,
                    "traj_id":      traj_id,
                    "source":       path.name,
                    "n_points":     len(traj_df),
                })

        except Exception as e:
            import traceback
            print(f"  ERROR {path.name}: {e}")
            traceback.print_exc()
            skipped += 1

    out_path = processed_dir / "trajectories.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(records, f)

    c = {0: sum(1 for r in records if r["label"] == 0),
         1: sum(1 for r in records if r["label"] == 1)}
    print(f"\nDone: {len(records)} saved, {skipped} skipped")
    print(f"  Label 0 (sailing-majority): {c[0]}")
    print(f"  Label 1 (fishing-majority): {c[1]}")
    print(f"  Saved to: {out_path}")
    return records


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Fishing Trajectory Dataset Downloader & Processor")
    print("=" * 55)

    if (RAW_DIR / "128_fishing_trajs.csv").exists():
        print("Raw data already present — skipping download.")
    else:
        download_kaggle(DATASET_SLUG, RAW_DIR)

    records = process_all(RAW_DIR, PROCESSED_DIR, target_length=512)

    if records:
        r = records[0]
        print(f"\nSample (traj_id={r['traj_id']}):")
        print(f"  features shape : {r['features'].shape}")
        print(f"  label          : {r['label']}")
        for i, name in enumerate(["lat", "lon", "speed", "heading(rad)", "turn_rate(rad/s)"]):
            col = r["features"][:, i]
            print(f"  {name:20s}: mean={col.mean():+.4f}  std={col.std():.4f}")


if __name__ == "__main__":
    main()