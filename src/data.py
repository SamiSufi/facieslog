"""Download, validate, and sort wireline well-log data."""

import os
import urllib.request
import pandas as pd

from .config import DATA_URL, TARGET_COL, GROUP_COL, DEPTH_COL


def load_well_logs(csv_path: str = "data/facies_vectors.csv", url: str = DATA_URL) -> pd.DataFrame:
    """Load SEG 2016 wireline well-log CSV, downloading if absent.

    Rows are sorted strictly by (Well Name, Depth) so downstream vertical
    lag, gradient, and rolling features never bleed across well boundaries.
    """
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    if not os.path.exists(csv_path):
        urllib.request.urlretrieve(url, csv_path)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=[GROUP_COL, DEPTH_COL]).copy()
    if TARGET_COL in df.columns:
        df = df.dropna(subset=[TARGET_COL]).copy()
        df[TARGET_COL] = df[TARGET_COL].astype(int)

    df[GROUP_COL] = df[GROUP_COL].astype(str).str.strip()
    df["Formation"] = df["Formation"].astype(str).str.strip()
    df = df.sort_values([GROUP_COL, DEPTH_COL]).reset_index(drop=True)
    return df
