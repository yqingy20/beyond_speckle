"""Offline verification of a copied training handoff."""

import argparse
import json
from pathlib import Path

import cv2

from src.data.audit import file_sha256, pixel_sha256, read_csv, validate_manifest
from src.data.preprocess import preprocess


def verify_handoff(root):
    root = Path(root).resolve()
    freeze = json.loads((root / "data/metadata/freeze_v1.json").read_text())
    for relative, expected in freeze["files"].items():
        target = (root / relative).resolve()
        if not target.is_relative_to(root) or not target.is_file() or file_sha256(target) != expected:
            raise ValueError(f"Delivery asset integrity mismatch: {relative}")
    manifest = read_csv(root / "data/manifest.csv")
    counts = validate_manifest(root, manifest)
    if len(manifest) != freeze["n_images"]:
        raise ValueError("Manifest count disagrees with frozen release")
    lookup = {row["image_id"]: row for row in manifest}
    reference = json.loads((root / "data/metadata/preprocess_reference.json").read_text())
    checked = 0
    for image_id, arms in reference["images"].items():
        image = cv2.imread(str(root / lookup[image_id]["image_path"]), cv2.IMREAD_GRAYSCALE)
        for arm, expected in arms.items():
            if pixel_sha256(preprocess(image, arm)) != expected:
                raise ValueError(f"Preprocessing reference mismatch: {image_id}, {arm}; check OpenCV version/config")
            checked += 1
    return {"status": "passed", "images": len(manifest), "asset_checksums": len(freeze["files"]),
            "preprocessing_reference_checks": checked, "counts": counts}


if __name__ == "__main__" and "__file__" in globals():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(json.dumps(verify_handoff(parser.parse_args().root), indent=2))
