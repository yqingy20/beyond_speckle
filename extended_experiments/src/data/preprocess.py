"""Deterministic image-only preprocessing; no geometry or normalization."""

from numbers import Integral, Real

import cv2
import numpy as np

ARMS = ("E0", "E1", "E2", "E3")


def preprocess(image_u8, arm, median_ksize=3, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Return a new uint8[H,W] image at the input's native resolution.

    E0: identity; E1: median; E2: CLAHE; E3: median followed by CLAHE.
    Masks must never be passed to this function.
    """
    if not isinstance(image_u8, np.ndarray) or image_u8.dtype != np.uint8:
        raise TypeError("image_u8 must be a numpy uint8 array")
    if image_u8.ndim != 2 or 0 in image_u8.shape:
        raise ValueError("image_u8 must be a nonempty grayscale HxW image")
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if isinstance(median_ksize, bool) or not isinstance(median_ksize, Integral):
        raise TypeError("median_ksize must be an odd integer")
    if median_ksize < 3 or median_ksize % 2 != 1:
        raise ValueError("median_ksize must be odd and at least 3")
    if not isinstance(clip_limit, Real) or not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("clip_limit must be finite and positive")
    if not isinstance(tile_grid_size, (tuple, list)) or len(tile_grid_size) != 2:
        raise ValueError("tile_grid_size must contain two positive integers")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in tile_grid_size):
        raise ValueError("tile_grid_size must contain two positive integers")
    result = image_u8.copy()
    if arm in ("E1", "E3"):
        result = cv2.medianBlur(result, int(median_ksize))
    if arm in ("E2", "E3"):
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(map(int, tile_grid_size)))
        result = clahe.apply(result)
    return result
