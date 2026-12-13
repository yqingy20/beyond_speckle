"""Operational image descriptors computed before experimental preprocessing."""

import cv2
import numpy as np

FEATURES = ("contrast", "speckle_proxy", "boundary_sharpness")


def compute_features(image_u8, mask_u8, patch_size=16):
    """Describe the original grayscale image; missing features remain NaN.

    Contrast: absolute lesion/ring mean difference divided by ring SD.
    Ring: elliptical dilation by max(3, round(2% of shorter image dimension)).
    Texture: median SD of lesion-free 16x16 patches, excluding the ring;
    at least 95% of a patch must have intensity >5/255.
    Boundary: average Sobel gradient magnitude on the inner one-pixel border.
    All intensity calculations use [0,1]. These are exploratory proxies.
    """
    if image_u8.dtype != np.uint8 or image_u8.ndim != 2 or mask_u8.shape != image_u8.shape:
        raise ValueError("Expected uint8 grayscale image and a matching mask")
    if mask_u8.ndim != 2 or not set(np.unique(mask_u8)).issubset({0, 1, 255}):
        raise ValueError("Mask must contain binary foreground values")
    image = image_u8.astype(np.float64) / 255.0
    lesion = mask_u8 > 0
    notes = []
    result = {name: float("nan") for name in FEATURES}
    if not np.any(lesion):
        return {**result, "validity_note": "empty_mask", "ring_pixels": 0, "background_patches": 0}
    radius = max(3, round(.02 * min(image.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    dilated = cv2.dilate(lesion.astype(np.uint8), kernel) > 0
    tissue = image_u8 > 5
    ring = dilated & ~lesion & tissue
    if np.count_nonzero(ring) < 32:
        notes.append("insufficient_ring")
    else:
        ring_std = float(image[ring].std())
        if ring_std <= 1 / 255:
            notes.append("low_variance_ring")
        else:
            result["contrast"] = abs(float(image[lesion].mean()) - float(image[ring].mean())) / ring_std
    patch_stds = []
    for y in range(0, image.shape[0] - patch_size + 1, patch_size):
        for x in range(0, image.shape[1] - patch_size + 1, patch_size):
            area = np.s_[y:y + patch_size, x:x + patch_size]
            valid = tissue[area]
            if not np.any(dilated[area]) and valid.mean() >= .95:
                patch_stds.append(float(image_u8[area][valid].astype(np.float64).std() / 255.0))
    if patch_stds:
        result["speckle_proxy"] = float(np.median(patch_stds))
    else:
        notes.append("no_valid_background_patches")
    eroded = cv2.erode(lesion.astype(np.uint8), np.ones((3, 3), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    boundary = lesion & ~eroded
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, scale=1 / 8)
    result["boundary_sharpness"] = float(np.hypot(gx, gy)[boundary].mean())
    return {**result, "validity_note": ";".join(notes) or "ok",
            "ring_pixels": int(ring.sum()), "background_patches": len(patch_stds)}


def fit_feature_bins(feature_rows, manifest_rows):
    train_ids = {row["image_id"] for row in manifest_rows if row["split"] == "train"}
    bins = {}
    for name in FEATURES:
        values = np.array([float(row[name]) for row in feature_rows if row["image_id"] in train_ids])
        values = values[np.isfinite(values)]
        if not len(values):
            bins[name] = {"q33": None, "q67": None, "n_train_valid": 0}
        else:
            q33, q67 = np.quantile(values, [1 / 3, 2 / 3], method="linear")
            bins[name] = {"q33": float(q33), "q67": float(q67), "n_train_valid": int(len(values))}
    return bins


def feature_bin(value, cutpoints):
    if not np.isfinite(value) or cutpoints["q33"] is None:
        return "missing"
    if cutpoints["q33"] == cutpoints["q67"]:
        return "medium"  # A constant descriptor cannot create meaningful tertiles.
    return "low" if value <= cutpoints["q33"] else "medium" if value <= cutpoints["q67"] else "high"
