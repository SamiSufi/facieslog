"""Domain-specific petrophysical and stratigraphic feature engineering."""

import numpy as np
import pandas as pd

from .config import CORE_LOGS, GROUP_COL, DROP_COLS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 60 geological features from wireline curves without using raw Depth.

    Feature groups:
    1. Sensor availability indicator (PE is absent on ~22% of rows).
    2. Petrophysical interactions (resistivity-gamma, porosity-gamma, PE cross-terms).
    3. Per-well z-scores and percentile ranks (corrects inter-well tool calibration drift).
    4. Vertical context within each well: +/-0.5 ft shifts, centered gradient,
       and centered rolling mean/std over 5-sample (2.5 ft) and 11-sample (5.5 ft) windows.
    5. Formation boundary flag marking transitions between geological formations.
    """
    f = df.copy()
    f["PE_is_missing"] = f["PE"].isna().astype(np.float32)

    # Petrophysical interactions
    f["GR_x_ILD"] = f["GR"] * f["ILD_log10"]
    f["PHIND_minus_DeltaPHI"] = f["PHIND"] - f["DeltaPHI"]
    f["Porosity_GR_ratio"] = f["PHIND"] / f["GR"].clip(lower=1.0)
    f["ILD_GR_ratio"] = f["ILD_log10"] / f["GR"].clip(lower=1.0)
    f["PE_x_PHIND"] = f["PE"] * f["PHIND"]

    # Per-well normalization
    g = f.groupby(GROUP_COL, sort=False)
    for col in CORE_LOGS:
        mu = g[col].transform("mean")
        sd = g[col].transform("std").replace(0, np.nan)
        f[f"{col}_well_z"] = (f[col] - mu) / sd
        f[f"{col}_well_pct"] = g[col].rank(pct=True)

    # Vertical stratigraphic context (never crosses well boundaries)
    g = f.groupby(GROUP_COL, sort=False)
    for col in CORE_LOGS:
        f[f"{col}_shift_m1"] = g[col].shift(1)
        f[f"{col}_shift_p1"] = g[col].shift(-1)
        f[f"{col}_grad_ctr"] = (g[col].shift(-1) - g[col].shift(1)) / 2.0
        for win in (5, 11):
            f[f"{col}_rmean_{win}"] = g[col].transform(
                lambda s: s.rolling(win, center=True, min_periods=1).mean()
            )
            f[f"{col}_rstd_{win}"] = g[col].transform(
                lambda s: s.rolling(win, center=True, min_periods=1).std()
            )

    f["Form_boundary"] = (
        (f["Formation"] != g["Formation"].shift(1))
        | (f["Formation"] != g["Formation"].shift(-1))
    ).astype(np.float32)

    return f


def get_feature_columns(feat_df: pd.DataFrame) -> list[str]:
    """Return ordered predictor columns excluding target, well ID, and raw Depth."""
    return [c for c in feat_df.columns if c not in DROP_COLS]
