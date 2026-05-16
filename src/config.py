"""Paths and shared constants."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
SUBMISSIONS = ROOT / "submissions"
FIGURES = ROOT / "figures"

TRAIN_CSV = DATA_RAW / "train.csv"
TEST_CSV = DATA_RAW / "test.csv"

for _d in (DATA_PROC, SUBMISSIONS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

TARGET_COLS = ["click_bool", "booking_bool", "gross_bookings_usd", "position"]
COMP_COLS = [f"comp{i}_{s}" for i in range(1, 9)
             for s in ("rate", "inv", "rate_percent_diff")]
ID_COLS = ["srch_id", "prop_id"]


def relevance(df):
    """5 = booked, 1 = clicked, 0 = neither."""
    return np.where(df["booking_bool"] == 1, 5,
                    np.where(df["click_bool"] == 1, 1, 0))
