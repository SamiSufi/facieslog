"""Stratigraphic post-processing and geological evaluation metrics."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import ADJACENT_FACIES


def smooth_probabilities_by_well(
    probs: np.ndarray,
    well_groups: np.ndarray,
    sigma: float = 1.2,
) -> np.ndarray:
    """Apply 1D Gaussian smoothing to class probabilities along depth per well.

    Input rows must already be sorted by Depth inside each well.
    """
    if sigma <= 0:
        return probs.copy()

    out = np.zeros_like(probs, dtype=np.float64)
    for well in np.unique(well_groups):
        idx = np.where(well_groups == well)[0]
        out[idx] = gaussian_filter1d(probs[idx], sigma=sigma, axis=0, mode="nearest")

    return out / (out.sum(axis=1, keepdims=True) + 1e-12)


def adjacent_accuracy(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Fraction of predictions matching the exact facies or a physical neighbor."""
    hits = sum(int(p) in ADJACENT_FACIES[int(t)] for t, p in zip(true_labels, pred_labels))
    return hits / len(true_labels)
