"""Download the UCI Online Retail II dataset and cache it as a single CSV.

Usage:  python -m src.download_data
"""
import io
import urllib.request
import zipfile

import pandas as pd

from src.config import DATA_RAW, DATASET_URL, RAW_CSV, RAW_XLSX


def download() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if not RAW_XLSX.exists():
        print(f"Downloading {DATASET_URL} ...")
        with urllib.request.urlopen(DATASET_URL) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extractall(DATA_RAW)
    if not RAW_CSV.exists():
        print("Converting both Excel sheets to CSV (takes ~2 minutes, done once) ...")
        sheets = pd.read_excel(RAW_XLSX, sheet_name=None)
        pd.concat(sheets.values(), ignore_index=True).to_csv(RAW_CSV, index=False)
    print(f"Raw data ready: {RAW_CSV}")


if __name__ == "__main__":
    download()
