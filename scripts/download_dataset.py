"""Standalone CLI script to download and extract the MovieLens dataset.

Run with: uv run python scripts/download_dataset.py

Downloads `ml-latest-small.zip` from GroupLens and extracts it to
`data/raw/ml-latest-small/`. Idempotent: if the dataset is already present,
does nothing. Not a DVC pipeline stage — run manually once, before `dvc add`.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
RAW_DIR = Path("data/raw")
DATASET_DIR = RAW_DIR / "ml-latest-small"
MARKER_FILE = DATASET_DIR / "ratings.csv"


def download_and_extract() -> None:
    """Download and extract the dataset if it is not already present."""
    if MARKER_FILE.exists():
        print(f"[SKIP] {MARKER_FILE} already exists — dataset already downloaded.")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "ml-latest-small.zip"

    print(f"[DOWNLOAD] Fetching {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, zip_path)

    print(f"[EXTRACT] Extracting {zip_path} to {RAW_DIR} ...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(RAW_DIR)

    zip_path.unlink()

    if not MARKER_FILE.exists():
        print(f"[FAIL] Expected {MARKER_FILE} after extraction, not found.")
        sys.exit(1)

    print(f"[OK] Dataset ready at {DATASET_DIR}")


if __name__ == "__main__":
    download_and_extract()
