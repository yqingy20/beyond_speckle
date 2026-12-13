"""One-time export on the original hash-matching platform; never rebaseline."""
import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import cv2

from src.data.audit import file_sha256, pixel_sha256, read_csv
from src.data.preprocess import preprocess
from tools.verify_patch_v2 import PIXEL_DIRECTORY, SUPPLEMENT, verify_supplement


def create_reference_pixels(root):
    root = Path(root).resolve()
    if (root / SUPPLEMENT).exists():
        raise ValueError("Reference supplement already exists; refusing to replace its baseline")
    reference_path = root / "data/metadata/preprocess_reference.json"
    reference = json.loads(reference_path.read_text())
    freeze = json.loads((root / "data/metadata/freeze_v1.json").read_text())
    manifest = {r["image_id"]: r for r in read_csv(root / "data/manifest.csv")}
    outputs = []
    for image_id, arms in reference["images"].items():
        row = manifest[image_id]
        if row["split"] != "train":
            raise ValueError("Reference export must use train images only")
        image = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_GRAYSCALE)
        for arm in ("E2", "E3"):
            pixels = preprocess(image, arm)
            if pixel_sha256(pixels) != arms[arm]:
                raise ValueError(f"This platform cannot reproduce frozen pixels: {image_id}/{arm}")
            outputs.append((image_id, arm, pixels, arms[arm]))
    directory = root / PIXEL_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"version": 2, "date": "2026-12-07", "platform": platform.platform(),
                "python": platform.python_version(), "opencv": cv2.__version__,
                "packages": {p: importlib.metadata.version(p) for p in ("opencv-python", "numpy")},
                "reference_manifest_sha256": file_sha256(reference_path),
                "verifier_patch": {"frozen_sha256": freeze["files"]["src/data/verify.py"],
                                   "patched_sha256": file_sha256(root / "src/data/verify.py")},
                "tolerance": {"max_abs_diff": 2, "different_pixel_fraction": .01},
                "images": {}, "additional_files": {}}
    for image_id, arm, pixels, expected in outputs:
        path = directory / f"{image_id}_{arm}.png"
        if path.exists():
            raise ValueError(f"Refusing to replace reference: {path}")
        if not cv2.imwrite(str(path), pixels):
            raise OSError(f"Cannot write {path}")
        relative = path.relative_to(root).as_posix()
        metadata["images"].setdefault(image_id, {})[arm] = {
            "path": relative, "file_sha256": file_sha256(path), "pixel_sha256": expected}
        metadata["additional_files"][relative] = file_sha256(path)
    for relative in ("tools/verify_patch_v2.py", "tools/create_reference_pixels_v2.py"):
        metadata["additional_files"][relative] = file_sha256(root / relative)
    (root / SUPPLEMENT).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return {"reference_pngs": len(outputs), "supplement_checksums": verify_supplement(root)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(json.dumps(create_reference_pixels(parser.parse_args().root), indent=2))
