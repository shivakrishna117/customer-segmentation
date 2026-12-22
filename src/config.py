"""Project-wide paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW_XLSX = DATA_RAW / "online_retail_II.xlsx"
RAW_CSV = DATA_RAW / "online_retail_II.csv"

RANDOM_STATE = 42

# Categorical colour slots (fixed order; colour follows the segment, never its rank)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#c8c8c8"
TEXT = "#191919"
TEXT_MUTED = "#666666"
