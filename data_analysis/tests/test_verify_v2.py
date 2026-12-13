"""Reject drift while allowing only small, sparse CLAHE pixel differences."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.data.audit import file_sha256, pixel_sha256


class VerifyV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root / "data/metadata/preprocess_reference_pixels"
        self.directory.mkdir(parents=True)
        self.reference = np.full((10, 10), 100, np.uint8)
        self.expected = pixel_sha256(self.reference)
        self.png = self.directory / "a_E2.png"
        cv2.imwrite(str(self.png), self.reference)
        self.meta = {"images": {"a": {"E2": {
            "path": self.png.relative_to(self.root).as_posix(),
            "file_sha256": file_sha256(self.png), "pixel_sha256": self.expected}}}}
        self.save_meta()

    def save_meta(self):
        (self.directory / "reference_pixels.json").write_text(json.dumps(self.meta))

    def test_one_percent_and_two_gray_levels_pass_only_for_clahe(self):
        from tools.verify_patch_v2 import verify_preprocessed
        self.meta["images"]["a"]["E3"] = self.meta["images"]["a"]["E2"].copy()
        self.save_meta()
        for delta in (-2, 2):
            changed = self.reference.copy()
            changed[0, 0] = 100 + delta
            for arm in ("E2", "E3"):
                got = verify_preprocessed(self.root, "a", arm, changed, self.expected)
                self.assertEqual(got["mode"], "tolerance")
                self.assertEqual(got["max_abs_diff"], 2)
                self.assertEqual(got["different_pixel_fraction"], .01)
        for arm in ("E0", "E1"):
            with self.assertRaises(ValueError):
                verify_preprocessed(self.root, "a", arm, changed, self.expected)

    def test_dense_or_large_changes_are_rejected_without_uint8_wraparound(self):
        from tools.verify_patch_v2 import verify_preprocessed
        for changes in [(2, 1), (1, 3), (1, 155)]:
            changed = self.reference.copy()
            changed.flat[:changes[0]] += changes[1]
            with self.assertRaises(ValueError):
                verify_preprocessed(self.root, "a", "E2", changed, self.expected)

    def test_exact_hash_does_not_require_a_pixel_supplement(self):
        from tools.verify_patch_v2 import verify_preprocessed
        self.assertEqual(verify_preprocessed(self.root, "a", "E3", self.reference, self.expected)["mode"], "exact")

    def test_corrupt_reference_is_rejected_even_if_supplement_checksum_is_rewritten(self):
        from tools.verify_patch_v2 import verify_preprocessed
        changed = self.reference.copy()
        changed[0, 0] += 1
        cv2.imwrite(str(self.png), changed)
        self.meta["images"]["a"]["E2"]["file_sha256"] = file_sha256(self.png)
        self.save_meta()
        with self.assertRaises(ValueError):
            verify_preprocessed(self.root, "a", "E2", changed, self.expected)

    def test_missing_reference_and_wrong_shape_fail_closed(self):
        from tools.verify_patch_v2 import verify_preprocessed
        changed = np.full((11, 10), 100, np.uint8)
        with self.assertRaises(ValueError):
            verify_preprocessed(self.root, "a", "E2", changed, self.expected)
        self.meta["images"]["a"]["E2"]["path"] = "missing.png"
        self.save_meta()
        with self.assertRaises(ValueError):
            verify_preprocessed(self.root, "a", "E2", changed, self.expected)

    def test_only_recorded_verifier_patch_gets_a_new_exact_checksum(self):
        from tools.verify_patch_v2 import verify_asset_checksum
        target = self.root / "src/data/verify.py"
        target.parent.mkdir(parents=True)
        target.write_text("patched verifier")
        new_sha = file_sha256(target)
        self.meta["verifier_patch"] = {"frozen_sha256": "old", "patched_sha256": new_sha}
        self.save_meta()
        self.assertEqual(verify_asset_checksum(self.root, "src/data/verify.py", "old"), "patched")
        target.write_text("unrecorded change")
        with self.assertRaises(ValueError):
            verify_asset_checksum(self.root, "src/data/verify.py", "old")
        other = self.root / "asset.py"
        other.write_text("changed")
        with self.assertRaises(ValueError):
            verify_asset_checksum(self.root, "asset.py", "old")


if __name__ == "__main__":
    unittest.main()
