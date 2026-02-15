"""
Download 3 AIS datasets for VQ-VAE compression experiments.
All 3 use NOAA MarineCadastre data from different months (Jan, Apr, Jul 2024).
"""

import requests
import zipfile
import io
import pandas as pd
import os
import time

VALID_TYPES   = [30, 60, 61, 62, 63, 64, 69,
                 70, 71, 72, 73, 74,
                 80, 81, 82, 83, 84, 85, 89]
MIN_VESSEL_ROWS = 65   # must be > window_size (64)


def _file_is_valid(path, min_vessels=10):
    """
    Return True if path exists AND has at least min_vessels rows with
    >= MIN_VESSEL_ROWS AIS points. This catches old files downloaded
    with the broken nrows=100000 cap that gave only ~10 pts per vessel.
    """
    if not os.path.exists(path):
        return False
    try:
        df = pd.read_csv(path, usecols=['MMSI', 'VesselType'], low_memory=False)
        counts = df.groupby('MMSI').size()
        good   = (counts >= MIN_VESSEL_ROWS).sum()
        if good < min_vessels:
            print(f"  ⚠ {path}: only {good} vessels with >= {MIN_VESSEL_ROWS} pts "
                  f"(need >= {min_vessels}) — will re-download")
            return False
        print(f"  ✓ {path} already valid ({good} qualifying vessels) — skipping download")
        return True
    except Exception as e:
        print(f"  ⚠ Could not validate {path}: {e} — will re-download")
        return False


def download_noaa_month(month_str, output_path, label):
    """
    Download NOAA AIS data for a given month (e.g. '01', '04', '07').
    Tries days 1-7 until we get a successful download with qualifying vessels.
    Reads the full file in 50k-row chunks (no nrows cap).
    """
    print(f"\n{'='*60}")
    print(f"DOWNLOADING: {label}")
    print(f"{'='*60}")

    if _file_is_valid(output_path):
        return   # already good

    # Remove stale/broken file if it exists
    if os.path.exists(output_path):
        os.remove(output_path)
        print(f"  Removed stale {output_path}")

    for day in range(1, 8):
        url = (f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/"
               f"2024/AIS_2024_{month_str}_{day:02d}.zip")
        print(f"  Trying day {day:02d}: {url}")

        try:
            t0 = time.time()
            r  = requests.get(url, timeout=180)
            r.raise_for_status()
            elapsed  = time.time() - t0
            size_mb  = len(r.content) / 1e6
            print(f"  Downloaded {size_mb:.1f} MB in {elapsed:.0f}s")

            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                csv_name = z.namelist()[0]
                print(f"  Extracting {csv_name} (full file, no row cap) ...")
                with z.open(csv_name) as f:
                    chunks = []
                    for chunk in pd.read_csv(
                            f,
                            chunksize=50_000,
                            usecols=['MMSI', 'BaseDateTime', 'LAT', 'LON', 'VesselType'],
                            low_memory=False):
                        chunk = chunk.dropna()
                        chunk = chunk[chunk['VesselType'].isin(VALID_TYPES)]
                        chunks.append(chunk)
                    df = pd.concat(chunks, ignore_index=True)

            print(f"  Valid-type rows: {len(df):,}")

            # Keep only vessels with enough rows for at least one window
            counts = df.groupby('MMSI').size()
            keep   = counts[counts >= MIN_VESSEL_ROWS].index
            df     = df[df['MMSI'].isin(keep)].copy()
            print(f"  Vessels with >= {MIN_VESSEL_ROWS} pts: {len(keep):,} ({len(df):,} rows)")

            if len(keep) == 0:
                print("  No qualifying vessels on this day, trying next ...")
                continue

            df.sort_values(['MMSI', 'BaseDateTime'], inplace=True)
            df.to_csv(output_path, index=False)
            size_out = os.path.getsize(output_path) / 1e6
            print(f"  ✓ Saved {output_path} ({size_out:.1f} MB, "
                  f"{df['MMSI'].nunique()} vessels, {len(df):,} rows)")
            return  # success

        except requests.exceptions.Timeout:
            print(f"  Timed out on day {day}, trying next ...")
        except requests.exceptions.HTTPError as e:
            print(f"  HTTP error on day {day}: {e}, trying next ...")
        except Exception as e:
            print(f"  Error on day {day}: {e}, trying next ...")

    raise RuntimeError(f"Failed to download {label} after trying 7 days")


def main():
    print("\n" + "="*60)
    print("AIS DATASET DOWNLOADER")
    print("="*60)
    print("3 months of NOAA AIS data: Jan / Apr / Jul 2024")
    print("Each full-day file is ~300-400 MB download, ~1-3 min each")
    print(f"Only vessels with >= {MIN_VESSEL_ROWS} AIS points are kept")

    datasets = [
        ("01", "marinecadastre_ais.csv", "MarineCadastre (NOAA Jan 2024)"),
        ("04", "ushant_ais.csv",         "Ushant/NOAA fallback (Apr 2024)"),
        ("07", "piraeus_ais.csv",        "Piraeus/NOAA fallback (Jul 2024)"),
    ]

    success_count = 0
    for month, path, label in datasets:
        try:
            download_noaa_month(month, path, label)
            success_count += 1
        except Exception as e:
            print(f"\n✗ {label} failed: {e}")

    print("\n" + "="*60)
    print(f"DOWNLOAD COMPLETE: {success_count}/3 datasets")
    print("="*60)

    if success_count > 0:
        print("\n✓ Ready to run experiments!")
        print("  Next step: python run_experiment.py")
    else:
        print("\n✗ No datasets downloaded. Check internet connection.")


if __name__ == "__main__":
    main()