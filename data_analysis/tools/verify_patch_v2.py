"""Strict release checks plus a sparse, bounded CLAHE-only pixel fallback."""
import json
from pathlib import Path

import cv2
import numpy as np

from src.data.audit import file_sha256, pixel_sha256

PIXEL_DIRECTORY = "data/metadata/preprocess_reference_pixels"
SUPPLEMENT = f"{PIXEL_DIRECTORY}/reference_pixels.json"
MAX_ABS_DIFF = 2
MAX_DIFFERENT_FRACTION = .01


def inside_root(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or unsafe verification asset: {relative}")
    return path


def load_supplement(root):
    return json.loads(inside_root(root, SUPPLEMENT).read_text())


def verify_asset_checksum(root, relative, expected):
    """The sole approved frozen-file replacement is this verifier's exact patch."""
    target = inside_root(root, relative)
    actual = file_sha256(target)
    if actual == expected:
        return "frozen"
    if relative == "src/data/verify.py":
        patch = load_supplement(root).get("verifier_patch", {})
        if patch.get("frozen_sha256") == expected and patch.get("patched_sha256") == actual:
            return "patched"
    raise ValueError(f"Delivery asset integrity mismatch: {relative}")


def verify_supplement(root):
    """Supplemental PNG/code checks are exact even on the hash-matching platform."""
    metadata = load_supplement(root)
    source = inside_root(root, "data/metadata/preprocess_reference.json")
    if file_sha256(source) != metadata["reference_manifest_sha256"]:
        raise ValueError("Pixel supplement belongs to a different frozen reference")
    reference = json.loads(source.read_text())
    expected_keys = {(image_id, arm) for image_id, arms in reference["images"].items()
                     for arm in arms if arm in ("E2", "E3")}
    actual_keys = {(image_id, arm) for image_id, arms in metadata["images"].items() for arm in arms}
    if expected_keys != actual_keys:
        raise ValueError("Pixel supplement must cover all frozen E2/E3 references exactly")
    count = 0
    for relative, expected in metadata["additional_files"].items():
        if file_sha256(inside_root(root, relative)) != expected:
            raise ValueError(f"Supplement asset integrity mismatch: {relative}")
        count += 1
    for image_id, arm in sorted(expected_keys):
        _reference_pixels(root, image_id, arm, reference["images"][image_id][arm], metadata)
    return count


def _reference_pixels(root, image_id, arm, expected, metadata):
    entry = metadata["images"].get(image_id, {}).get(arm)
    if not entry or entry["pixel_sha256"] != expected:
        raise ValueError(f"Reference pixels are not bound to frozen hash: {image_id}, {arm}")
    path = inside_root(root, entry["path"])
    if file_sha256(path) != entry["file_sha256"]:
        raise ValueError(f"Reference PNG checksum mismatch: {image_id}, {arm}")
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 2 or pixels.dtype != np.uint8 or pixel_sha256(pixels) != expected:
        raise ValueError(f"Reference PNG pixels disagree with frozen hash: {image_id}, {arm}")
    return pixels


def verify_preprocessed(root, image_id, arm, actual, expected):
    if pixel_sha256(actual) == expected:
        return {"image_id": image_id, "arm": arm, "mode": "exact",
                "max_abs_diff": 0, "different_pixel_fraction": 0.0}
    if arm not in ("E2", "E3"):
        raise ValueError(f"Preprocessing exact reference mismatch: {image_id}, {arm}")
    reference = _reference_pixels(root, image_id, arm, expected, load_supplement(root))
    if actual.dtype != np.uint8 or actual.shape != reference.shape:
        raise ValueError(f"Preprocessing shape/dtype mismatch: {image_id}, {arm}")
    # Signed arithmetic prevents uint8 subtraction from wrapping around.
    difference = np.abs(actual.astype(np.int16) - reference.astype(np.int16))
    maximum = int(difference.max())
    changed = float(np.count_nonzero(difference) / difference.size)
    if maximum > MAX_ABS_DIFF or changed > MAX_DIFFERENT_FRACTION:
        raise ValueError(f"Preprocessing tolerance exceeded: {image_id}, {arm}; "
                         f"max_abs_diff={maximum}, different_pixel_fraction={changed:.8f}; "
                         "limits are <=2 and <=0.01; check OpenCV version/config")
    return {"image_id": image_id, "arm": arm, "mode": "tolerance",
            "max_abs_diff": maximum, "different_pixel_fraction": changed}
