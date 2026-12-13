"""Offline verification of a copied training handoff."""

import argparse
import json
from pathlib import Path

import cv2

from src.data.audit import read_csv, validate_manifest
from src.data.preprocess import preprocess
from tools.verify_patch_v2 import SUPPLEMENT, verify_asset_checksum, verify_preprocessed, verify_supplement


def verify_handoff(root):
    root = Path(root).resolve()
    freeze = json.loads((root / "data/metadata/freeze_v1.json").read_text())
    patched_checks = 0
    for relative, expected in freeze["files"].items():
        patched_checks += verify_asset_checksum(root, relative, expected) == "patched"
    supplement_checks = verify_supplement(root) if (root / SUPPLEMENT).exists() else 0
    manifest = read_csv(root / "data/manifest.csv")
    counts = validate_manifest(root, manifest)
    if len(manifest) != freeze["n_images"]:
        raise ValueError("Manifest count disagrees with frozen release")
    lookup = {row["image_id"]: row for row in manifest}
    reference = json.loads((root / "data/metadata/preprocess_reference.json").read_text())
    checks = []
    for image_id, arms in reference["images"].items():
        image = cv2.imread(str(root / lookup[image_id]["image_path"]), cv2.IMREAD_GRAYSCALE)
        for arm, expected in arms.items():
            checks.append(verify_preprocessed(root, image_id, arm, preprocess(image, arm), expected))
    return {"status": "passed", "images": len(manifest), "asset_checksums": len(freeze["files"]),
            "patched_verifier_checksums": patched_checks, "supplement_checksums": supplement_checks,
            "preprocessing_reference_checks": len(checks),
            "preprocessing_exact_matches": sum(c["mode"] == "exact" for c in checks),
            "preprocessing_tolerance_matches": sum(c["mode"] == "tolerance" for c in checks),
            "preprocessing_details": checks, "counts": counts}


if __name__ == "__main__" and "__file__" in globals():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(json.dumps(verify_handoff(parser.parse_args().root), indent=2))
