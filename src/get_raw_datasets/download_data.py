"""
Downloads the raw Fishing Trajectories CSV from Kaggle.

Dataset: https://www.kaggle.com/datasets/thedevastator/detailed-labelled-fishing-trajectories-from-ais

Usage (from project root):
    python src/get_raw_datasets/download_data.py
"""

import os
from pathlib import Path

_ROOT        = Path(__file__).resolve().parent.parent.parent
RAW_DIR      = _ROOT / "data" / "raw"
DATASET_SLUG = "thedevastator/detailed-labelled-fishing-trajectories-from-ais"


def download_kaggle(dataset_slug: str, dest_dir: Path) -> None:
    try:
        import kaggle  # noqa: F401
    except ImportError:
        raise ImportError("Run: pip install kaggle  and set up ~/.kaggle/kaggle.json")
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {dataset_slug}")
    os.system(f'kaggle datasets download -d "{dataset_slug}" -p "{dest_dir}" --unzip')
    print(f"Done. Files in: {dest_dir}")


def main():
    if (RAW_DIR / "128_fishing_trajs.csv").exists():
        print("Raw data already present — skipping download.")
    else:
        download_kaggle(DATASET_SLUG, RAW_DIR)


if __name__ == "__main__":
    main()