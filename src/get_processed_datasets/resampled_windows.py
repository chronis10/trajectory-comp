"""
Processes raw AIS CSV files into per-trajectory (512, 5) feature arrays,
resampling every trajectory to exactly --length points regardless of
how many raw GPS points it has.

This is the original processing pipeline, now separated from downloading.

Output pickle schema (list of dicts):
    features     : (target_length, 5) float32  [lat, lon, speed, heading, turn_rate]
    point_labels : (target_length,)   int32     per-point binary fishing label
    label        : int                          1 if majority points are fishing
    traj_id      : str / int
    source       : str                          original CSV filename
    n_points     : int                          raw GPS point count before resampling

Usage (from project root):
    python src/get_processed_datasets/resampled_windows.py
    python src/get_processed_datasets/resampled_windows.py --length 512 --out data/processed/trajectories.pkl
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

_ROOT         = Path(__file__).resolve().parent.parent.parent
RAW_DIR       = _ROOT / "data" / "raw"
PROCESSED_DIR = _ROOT / "data" / "processed"

COLUMN_ALIASES = {
    "lat": "lat",        "latitude":  "lat",
    "lon": "lon",        "longitude": "lon",
    "t": "t",            "timestamp": "t",   "time": "t",
    "datetime": "t",     "date_time": "t",
    "euc_speed": "speed","speed": "speed",
    "bearing":     "heading_deg",
    "heading":     "heading_deg",
    "signed_turn": "turn_rate_deg",
    "turn_rate":   "turn_rate_deg",
    "id": "id",          "mmsi": "id",
    "label": "label",    "fishing": "label",
    "x": "x",            "y": "y",
    "distancetoshore": "distancetoshore",
    "distance_gap": "distance_gap",
    "time_gap": "time_gap",
}

REQUIRED_CANONICAL = {"lat", "lon", "label"}


# ── Column normalisation ──────────────────────────────────────────────────────

def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})


def validate_columns(df: pd.DataFrame, filename: str) -> None:
    missing = REQUIRED_CANONICAL - set(df.columns)
    if missing:
        raise ValueError(f"{filename}: missing {missing} after remapping. Got: {list(df.columns)}")


# ── Load and clean ────────────────────────────────────────────────────────────

def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = normalise_columns(df)
    validate_columns(df, path.name)
    df["label_raw"] = df["label"].astype(str).str.strip().str.lower()
    df["label"]     = df["label_raw"].str.contains("fishing").astype(int)
    if "t" in df.columns:
        parsed = pd.to_datetime(df["t"], utc=True, errors="coerce")
        df["t"] = parsed if parsed.notna().sum() > len(df) * 0.5 else pd.to_numeric(df["t"], errors="coerce")
    else:
        df["t"] = np.arange(len(df), dtype=float)
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def split_by_trajectory(df: pd.DataFrame) -> list:
    if "id" not in df.columns:
        return [df]
    groups = []
    for _, group in df.groupby("id", sort=True):
        groups.append(group.copy().sort_values("t").reset_index(drop=True))
    print(f"  Split into {len(groups)} trajectories by 'id'.")
    return groups


# ── Feature computation ───────────────────────────────────────────────────────

def _get_dt(traj_df: pd.DataFrame) -> np.ndarray:
    if "t" in traj_df.columns:
        t_vals = traj_df["t"]
        t_sec  = (t_vals - t_vals.iloc[0]).dt.total_seconds().values.astype(np.float64) \
                 if pd.api.types.is_datetime64_any_dtype(t_vals) \
                 else pd.to_numeric(t_vals, errors="coerce").fillna(0).values.astype(np.float64)
        dt = np.diff(t_sec, prepend=t_sec[0])
        dt[dt <= 0] = 1.0
        return dt
    return np.ones(len(traj_df), dtype=np.float64)


def build_features(traj_df: pd.DataFrame) -> np.ndarray:
    T    = len(traj_df)
    lats = traj_df["lat"].values.astype(np.float64)
    lons = traj_df["lon"].values.astype(np.float64)
    dt   = _get_dt(traj_df)

    # speed
    if "speed" in traj_df.columns and traj_df["speed"].notna().sum() > T * 0.5:
        speed = traj_df["speed"].fillna(0).values.astype(np.float64)
    else:
        speed = np.zeros(T)
        for i in range(1, T):
            speed[i] = np.sqrt((lats[i]-lats[i-1])**2 + (lons[i]-lons[i-1])**2) / max(dt[i], 1e-6)

    # heading
    if "heading_deg" in traj_df.columns and traj_df["heading_deg"].notna().sum() > T * 0.5:
        heading = (np.deg2rad(traj_df["heading_deg"].fillna(0).values.astype(np.float64)) + np.pi) % (2*np.pi) - np.pi
    else:
        heading = np.zeros(T)
        for i in range(1, T):
            heading[i] = np.arctan2(lats[i]-lats[i-1], lons[i]-lons[i-1])

    # turn rate
    if "turn_rate_deg" in traj_df.columns and traj_df["turn_rate_deg"].notna().sum() > T * 0.5:
        turn_rate = np.deg2rad(traj_df["turn_rate_deg"].fillna(0).values.astype(np.float64))
    else:
        turn_rate = np.zeros(T)
        for i in range(1, T):
            dh = (heading[i] - heading[i-1] + np.pi) % (2*np.pi) - np.pi
            turn_rate[i] = dh / max(dt[i], 1e-6)

    return np.stack([lats, lons, speed, heading, turn_rate], axis=1).astype(np.float32)


# ── Resampling ────────────────────────────────────────────────────────────────

def resample_trajectory(features: np.ndarray, target_length: int) -> np.ndarray:
    T = len(features)
    if T == target_length:
        return features
    old_idx   = np.linspace(0, 1, T)
    new_idx   = np.linspace(0, 1, target_length)
    resampled = np.zeros((target_length, features.shape[1]), dtype=np.float32)
    for col in range(features.shape[1]):
        if col == 3:  # heading: unit-circle interpolation
            sin_h = np.interp(new_idx, old_idx, np.sin(features[:, col]))
            cos_h = np.interp(new_idx, old_idx, np.cos(features[:, col]))
            resampled[:, col] = np.arctan2(sin_h, cos_h).astype(np.float32)
        else:
            resampled[:, col] = np.interp(new_idx, old_idx, features[:, col]).astype(np.float32)
    return resampled


# ── Main processing ───────────────────────────────────────────────────────────

def process_all(raw_dir: Path, out_path: Path, target_length: int = 512) -> list:
    csvs = sorted(raw_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}.")
    print(f"Found {len(csvs)} CSV file(s). Resampling to {target_length} pts per trajectory.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    records, skipped = [], 0

    for path in csvs:
        try:
            df = load_and_clean(path)
            for traj_df in split_by_trajectory(df):
                traj_id = traj_df["id"].iloc[0] if "id" in traj_df.columns else 0
                if len(traj_df) < 10:
                    print(f"  SKIP {traj_id}: only {len(traj_df)} points")
                    skipped += 1
                    continue

                features     = resample_trajectory(build_features(traj_df), target_length)
                raw_pt       = traj_df["label"].values.astype(np.float32)
                pt_resampled = resample_trajectory(raw_pt.reshape(-1, 1), target_length)[:, 0]
                point_labels = (pt_resampled >= 0.5).astype(np.int32)

                records.append({
                    "features":     features,
                    "point_labels": point_labels,
                    "label":        int(traj_df["label"].mean() >= 0.5),
                    "traj_id":      traj_id,
                    "source":       path.name,
                    "n_points":     len(traj_df),
                })
        except Exception as e:
            import traceback
            print(f"  ERROR {path.name}: {e}")
            traceback.print_exc()
            skipped += 1

    with open(out_path, "wb") as f:
        pickle.dump(records, f)

    c = {0: sum(1 for r in records if r["label"] == 0),
         1: sum(1 for r in records if r["label"] == 1)}
    print(f"\nDone: {len(records)} saved, {skipped} skipped")
    print(f"  Label 0 (sailing-majority): {c[0]}")
    print(f"  Label 1 (fishing-majority): {c[1]}")
    print(f"  Saved to: {out_path}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=512,    help="Resample target length (default 512)")
    parser.add_argument("--input",  default=str(RAW_DIR),     help="Raw data directory")
    parser.add_argument("--out",    default=str(PROCESSED_DIR / "trajectories.pkl"), help="Output pickle path")
    args = parser.parse_args()
    process_all(Path(args.input), Path(args.out), target_length=args.length)


if __name__ == "__main__":
    main()