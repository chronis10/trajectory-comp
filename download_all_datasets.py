"""
Download 3 balanced AIS datasets for VQ-VAE compression experiments.

KEY DIFFERENCE from previous version:
  Old: downloaded 1 day per dataset → dominated by cargo/tanker/fishing
       → sailing, tug, military, pilot, sar_law had 0 samples → broken 9-class

  New: downloads multiple days per month, accumulating vessels per class,
       stops when ALL 9 classes have >= TARGET_PER_CLASS qualifying vessels,
       then balances by capping each class to the same count.
       Result: equal representation of all 9 vessel types.

3 datasets = 3 months of NOAA MarineCadastre:
  marinecadastre_ais.csv  → January 2024
  ushant_ais.csv          → April 2024
  piraeus_ais.csv         → July 2024
"""

import requests
import zipfile
import io
import pandas as pd
import numpy as np
import os
import time

# ── Constants ─────────────────────────────────────────────────────────────────

MIN_VESSEL_ROWS  = 65    # vessel must have >= this many AIS points (> window_size=64)
TARGET_PER_CLASS = 100   # target qualifying vessels per class
MAX_DAYS         = 31    # scan at most this many days per month

# 9-class vessel type groups (ITU-R M.1371-5 Table 52)
CLASS_CODES = {
    "cargo":     list(range(70, 80)),   # 70-79
    "tanker":    list(range(80, 90)),   # 80-89
    "fishing":   [30],
    "passenger": list(range(60, 70)),   # 60-69
    "sailing":   [36],
    "tug":       [52],
    "military":  [35],
    "pilot":     [50],
    "sar_law":   [51, 55],              # SAR + law enforcement grouped (both rare)
}

ALL_VALID_CODES = [code for codes in CLASS_CODES.values() for code in codes]


# ── Fetch one day from NOAA ───────────────────────────────────────────────────

def _fetch_day(month_str, day):
    """Download and parse one day of NOAA AIS data. Returns DataFrame or None."""
    url = (f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/"
           f"2024/AIS_2024_{month_str}_{day:02d}.zip")
    print(f"    Fetching day {day:02d}: {url}")

    t0 = time.time()
    r  = requests.get(url, timeout=180)
    r.raise_for_status()
    elapsed = time.time() - t0
    print(f"    Downloaded {len(r.content)/1e6:.1f} MB in {elapsed:.0f}s")

    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        with z.open(z.namelist()[0]) as f:
            chunks = []
            for chunk in pd.read_csv(
                    f,
                    chunksize=50_000,
                    usecols=["MMSI", "BaseDateTime", "LAT", "LON", "VesselType"],
                    low_memory=False):
                chunk = chunk.dropna()
                chunk = chunk[chunk["VesselType"].isin(ALL_VALID_CODES)]
                if not chunk.empty:
                    chunks.append(chunk)

    if not chunks:
        return None
    return pd.concat(chunks, ignore_index=True)


# ── Count qualifying vessels per class ───────────────────────────────────────

def _class_counts(df):
    """Return dict of {class_name: n_qualifying_vessels} for the given DataFrame."""
    if df.empty:
        return {cls: 0 for cls in CLASS_CODES}
    vessel_point_counts = df.groupby("MMSI").size()
    qualifying_mmsis    = set(vessel_point_counts[vessel_point_counts >= MIN_VESSEL_ROWS].index)
    result = {}
    for cls, codes in CLASS_CODES.items():
        mmsis_in_class = set(df[df["VesselType"].isin(codes)]["MMSI"].unique())
        result[cls]    = len(mmsis_in_class & qualifying_mmsis)
    return result


# ── Main download function ────────────────────────────────────────────────────

def download_balanced(month_str, output_path, label):
    """
    Download days 1..MAX_DAYS for the given month, accumulating data until
    every one of the 9 vessel classes has >= TARGET_PER_CLASS qualifying vessels.
    Then balance: cap each class to the same count and save.
    """
    print(f"\n{'='*60}")
    print(f"DOWNLOADING: {label}")
    print(f"{'='*60}")

    # ── Check if existing file is already balanced ────────────────────────────
    if os.path.exists(output_path):
        try:
            existing = pd.read_csv(output_path, usecols=["MMSI", "VesselType"],
                                   low_memory=False)
            counts   = _class_counts(existing)
            if all(v >= TARGET_PER_CLASS for v in counts.values()):
                print(f"  Already balanced ({min(counts.values())} min vessels/class) — skipping")
                for cls, n in counts.items():
                    print(f"    {cls:12s}: {n}")
                return
            print(f"  Existing file not balanced (min={min(counts.values())}) — re-downloading")
        except Exception as e:
            print(f"  Could not validate existing file: {e} — re-downloading")
        os.remove(output_path)

    # ── Accumulate days until all classes are satisfied ───────────────────────
    accumulated = pd.DataFrame()

    for day in range(1, MAX_DAYS + 1):
        try:
            day_df = _fetch_day(month_str, day)
        except requests.exceptions.HTTPError as e:
            print(f"    HTTP {e} — skipping day {day}")
            continue
        except requests.exceptions.Timeout:
            print(f"    Timeout — skipping day {day}")
            continue
        except Exception as e:
            print(f"    Error: {e} — skipping day {day}")
            continue

        if day_df is None or day_df.empty:
            print(f"    No valid rows on day {day}")
            continue

        accumulated = pd.concat([accumulated, day_df], ignore_index=True)
        # Drop duplicate pings (same vessel, same timestamp across days)
        accumulated.drop_duplicates(subset=["MMSI", "BaseDateTime"], inplace=True)

        counts = _class_counts(accumulated)
        min_count = min(counts.values())
        summary   = " | ".join(f"{k}:{v}" for k, v in counts.items())
        print(f"  After day {day:02d}: {summary}")

        if min_count >= TARGET_PER_CLASS:
            print(f"  All 9 classes have >= {TARGET_PER_CLASS} vessels. Stopping.")
            break
    else:
        min_count = min(_class_counts(accumulated).values())
        print(f"  Reached day limit. Min class count = {min_count}. Proceeding with what we have.")

    if accumulated.empty:
        raise RuntimeError(f"No data downloaded for {label}")

    # ── Balance: keep only qualifying vessels, cap each class equally ─────────
    vessel_point_counts = accumulated.groupby("MMSI").size()
    qualifying_mmsis    = set(vessel_point_counts[vessel_point_counts >= MIN_VESSEL_ROWS].index)
    accumulated         = accumulated[accumulated["MMSI"].isin(qualifying_mmsis)].copy()

    counts = _class_counts(accumulated)
    cap    = min(min(counts.values()), TARGET_PER_CLASS)
    if cap == 0:
        raise RuntimeError(f"No qualifying vessels found for {label}")

    print(f"\n  Balancing: capping each class to {cap} vessels")

    rng            = np.random.default_rng(42)
    balanced_parts = []

    for cls, codes in CLASS_CODES.items():
        cls_mmsis = accumulated[accumulated["VesselType"].isin(codes)]["MMSI"].unique()
        cls_mmsis = [m for m in cls_mmsis if m in qualifying_mmsis]
        if len(cls_mmsis) == 0:
            print(f"    WARNING: no qualifying vessels for class {cls} — skipping")
            continue
        n      = min(len(cls_mmsis), cap)
        chosen = rng.choice(cls_mmsis, size=n, replace=False)
        balanced_parts.append(accumulated[accumulated["MMSI"].isin(chosen)])

    if not balanced_parts:
        raise RuntimeError(f"No balanced data produced for {label}")

    final = pd.concat(balanced_parts, ignore_index=True)
    final.sort_values(["MMSI", "BaseDateTime"], inplace=True)
    final.to_csv(output_path, index=False)

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"\n  Saved {output_path} ({size_mb:.1f} MB)")
    print(f"  {final['MMSI'].nunique()} total vessels, {len(final):,} rows")
    print(f"  Class breakdown:")
    for cls, codes in CLASS_CODES.items():
        n = final[final["VesselType"].isin(codes)]["MMSI"].nunique()
        print(f"    {cls:12s}: {n} vessels")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("BALANCED AIS DATASET DOWNLOADER")
    print("="*60)
    print(f"Target : {TARGET_PER_CLASS} vessels per class (9 classes)")
    print(f"Min pts: {MIN_VESSEL_ROWS} AIS points per vessel")
    print(f"Source : NOAA MarineCadastre 2024")
    print("="*60)

    datasets = [
        ("01", "marinecadastre_ais.csv", "MarineCadastre Jan 2024"),
        ("04", "ushant_ais.csv",         "Ushant/NOAA Apr 2024"),
        ("07", "piraeus_ais.csv",        "Piraeus/NOAA Jul 2024"),
    ]

    success = 0
    for month, path, label in datasets:
        try:
            download_balanced(month, path, label)
            success += 1
        except Exception as e:
            print(f"\n  FAILED: {label}: {e}")

    print("\n" + "="*60)
    print(f"DONE: {success}/3 datasets downloaded and balanced")
    print("="*60)
    if success > 0:
        print("Next: python train_traj.py --dataset ais --epochs 50")
    else:
        print("No datasets. Check internet connection.")


if __name__ == "__main__":
    main()