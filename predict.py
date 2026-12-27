"""Inference utility averaging all saved Leave-One-Well-Out fold models."""

import glob
import os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .config import DEPTH_COL, FACIES_NAMES, GROUP_COL, SMOOTHING_SIGMA
from .features import build_features, get_feature_columns
from .postprocess import smooth_probabilities_by_well


def predict_well_log_facies(
    well_df: pd.DataFrame,
    models_dir: str = "outputs/models",
    sigma: float = SMOOTHING_SIGMA,
) -> pd.DataFrame:
    """Predict rock facies for a new well DataFrame.

    Required columns:
        ['Well Name', 'Formation', 'Depth', 'GR', 'ILD_log10', 'DeltaPHI',
         'PHIND', 'PE', 'NM_M', 'RELPOS']
    """
    model_paths = sorted(glob.glob(os.path.join(models_dir, "catboost_fold_*.cbm")))
    if not model_paths:
        raise FileNotFoundError(f"No fold models found in {models_dir}. Run `python -m src.train` first.")

    df_in = well_df.copy().sort_values([GROUP_COL, DEPTH_COL]).reset_index(drop=True)
    feat_in = build_features(df_in)
    feature_cols = get_feature_columns(feat_in)

    probs = np.zeros((len(df_in), len(FACIES_NAMES)), dtype=np.float64)
    for path in model_paths:
        model = CatBoostClassifier()
        model.load_model(path)
        probs += model.predict_proba(feat_in[feature_cols]) / len(model_paths)

    probs = smooth_probabilities_by_well(probs, df_in[GROUP_COL].values, sigma=sigma)

    out = df_in[[GROUP_COL, DEPTH_COL, "Formation"]].copy()
    out["Predicted_Facies_ID"] = probs.argmax(axis=1) + 1
    out["Predicted_Facies_Name"] = out["Predicted_Facies_ID"].map(FACIES_NAMES)
    out["Confidence"] = probs.max(axis=1).round(4)
    return out
