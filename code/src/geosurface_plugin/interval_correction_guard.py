"""Remove hard sector/zone routing seams from interval-model corrections."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def regularize_interval_correction(correction: np.ndarray, unknown_indices: np.ndarray,
                                   known: np.ndarray, strength: float = .80) -> tuple[np.ndarray, float]:
    """Blend only the predicted correction across routing-cell borders.

    The champion surface and known values are not smoothed. The final topology
    gate still checks the resulting full stack before it can be accepted.
    """
    sigma = float(np.clip(.012 * min(known.shape), 3.0, 28.0))
    mutable = ~known
    field = np.zeros(known.shape, dtype=np.float32)
    field.ravel()[unknown_indices] = np.asarray(correction, dtype=np.float32)
    support = mutable.astype(np.float32)
    average = gaussian_filter(field, sigma=sigma, mode="nearest") / np.maximum(
        gaussian_filter(support, sigma=sigma, mode="nearest"), 1.0e-5)
    routed = (1.0-strength)*field.ravel()[unknown_indices] + strength*average.ravel()[unknown_indices]
    return routed.astype(np.float32), sigma
