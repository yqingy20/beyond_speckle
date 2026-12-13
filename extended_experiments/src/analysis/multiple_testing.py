"""Holm correction used by current feature analyses; original definition."""
import numpy as np

def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    result = np.full(len(p), np.nan)
    indices = np.flatnonzero(np.isfinite(p))
    order = indices[np.argsort(p[indices], kind="stable")]
    if len(order):
        result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return result
