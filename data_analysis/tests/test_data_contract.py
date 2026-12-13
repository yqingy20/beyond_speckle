"""Tests for leakage, mask encoding, and preprocessing contract failures."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


class PreprocessingContractTests(unittest.TestCase):
    def preprocess(self, *args, **kwargs):
        from src.data.preprocess import preprocess
        return preprocess(*args, **kwargs)

    def test_e0_preserves_pixels_and_does_not_alias_input(self):
        image = np.arange(99, dtype=np.uint8).reshape(9, 11)
        result = self.preprocess(image, "E0")
        np.testing.assert_array_equal(result, image)
        result[0, 0] = 255
        self.assertEqual(int(image[0, 0]), 0)

    def test_median_removes_an_isolated_impulse_without_changing_input(self):
        image = np.zeros((9, 11), dtype=np.uint8)
        image[4, 5] = 255
        result = self.preprocess(image, "E1")
        self.assertEqual(int(result.sum()), 0)
        self.assertEqual(int(image[4, 5]), 255)

    def test_clahe_parameters_and_combination_order_match_the_contract(self):
        image = ((np.arange(31 * 47).reshape(31, 47) * 37) % 256).astype(np.uint8)
        before = image.copy()
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast_only = clahe.apply(image)
        median_then_contrast = clahe.apply(cv2.medianBlur(image, 3))
        contrast_then_median = cv2.medianBlur(contrast_only, 3)
        self.assertFalse(np.array_equal(median_then_contrast, contrast_then_median))
        np.testing.assert_array_equal(self.preprocess(image, "E2"), contrast_only)
        np.testing.assert_array_equal(self.preprocess(image, "E3"), median_then_contrast)
        np.testing.assert_array_equal(image, before)

    def test_all_arms_preserve_native_resolution_and_uint8(self):
        image = np.full((17, 29), 80, dtype=np.uint8)
        for arm in ("E0", "E1", "E2", "E3"):
            with self.subTest(arm=arm):
                result = self.preprocess(image, arm)
                self.assertEqual(result.shape, (17, 29))
                self.assertEqual(result.dtype, np.uint8)

    def test_invalid_images_and_ambiguous_parameters_are_rejected(self):
        valid = np.zeros((9, 9), dtype=np.uint8)
        cases = [
            (valid, {"arm": "raw"}),
            (valid.astype(np.float32), {"arm": "E1"}),
            (np.zeros((9, 9, 3), dtype=np.uint8), {"arm": "E2"}),
            (np.zeros((0, 9), dtype=np.uint8), {"arm": "E0"}),
            (valid, {"arm": "E1", "median_ksize": 4}),
            (valid, {"arm": "E2", "clip_limit": 0}),
            (valid, {"arm": "E2", "tile_grid_size": (0, 8)}),
        ]
        for image, kwargs in cases:
            with self.subTest(kwargs=kwargs, shape=image.shape):
                with self.assertRaises((ValueError, TypeError)):
                    self.preprocess(image, **kwargs)


class AuditContractTests(unittest.TestCase):
    def test_mirrored_acquisitions_are_detected_as_near_duplicate_candidates(self):
        from src.data.audit import scan_raw, candidate_pairs
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "data/raw/zenodo_21128640/BUSI/images"
            labels = root / "data/raw/zenodo_21128640/BUSI/labels"
            images.mkdir(parents=True)
            labels.mkdir()
            generator = np.random.default_rng(42)
            base = generator.integers(0, 256, (48, 64), dtype=np.uint8)
            unrelated = generator.integers(0, 256, (48, 64), dtype=np.uint8)
            mask = np.zeros((48, 64), dtype=np.uint8)
            mask[20:30, 20:30] = 1
            for name, image in [("benign_a", base), ("benign_b", base[:, ::-1]), ("malignant_c", unrelated)]:
                cv2.imwrite(str(images / f"{name}.png"), image)
                cv2.imwrite(str(labels / f"{name}.png"), mask)
            pairs = candidate_pairs(root, scan_raw(root))
            self.assertEqual({(r["image_a"], r["image_b"]) for r in pairs}, {("benign_a", "benign_b")})

    def test_duplicate_groups_are_transitive_and_order_independent(self):
        from src.data.audit import build_groups
        groups = build_groups(["a", "b", "c", "d"], [("a", "b"), ("b", "c")])
        self.assertEqual(groups["a"], groups["c"])
        self.assertNotEqual(groups["a"], groups["d"])
        self.assertEqual(groups, build_groups(["d", "c", "b", "a"], [("c", "b"), ("b", "a")]))

    def test_unknown_duplicate_ids_cannot_silently_drop_a_group_edge(self):
        from src.data.audit import build_groups
        with self.assertRaises(ValueError):
            build_groups(["a", "b"], [("a", "unknown")])

    def test_stratified_split_is_reproducible_without_group_leakage(self):
        from src.data.audit import assign_splits
        rows = []
        for i in range(100):
            rows.append({"image_id": f"id_{i:03}", "group_id": f"group_{i // 2:02}",
                         "class_label": "benign" if i < 70 else "malignant"})
        split = assign_splits(rows, seed=20261203)
        self.assertEqual(split, assign_splits(list(reversed(rows)), seed=20261203))
        self.assertEqual(set(split), {r["image_id"] for r in rows})
        for group in {r["group_id"] for r in rows}:
            self.assertEqual(len({split[r["image_id"]] for r in rows if r["group_id"] == group}), 1)
        totals = Counter(split.values())
        for name, target in [("train", 70), ("val", 15), ("test", 15)]:
            self.assertLessEqual(abs(totals[name] - target), 2)
        for label, count in [("benign", 70), ("malignant", 30)]:
            for name, fraction in [("train", .7), ("val", .15), ("test", .15)]:
                got = sum(r["class_label"] == label and split[r["image_id"]] == name for r in rows)
                self.assertLessEqual(abs(got - count * fraction), 2)

    def test_mixed_class_group_stays_together(self):
        from src.data.audit import assign_splits
        rows = [{"image_id": str(i), "group_id": "shared" if i < 2 else str(i),
                 "class_label": "benign" if i % 2 else "malignant"} for i in range(40)]
        split = assign_splits(rows, seed=20261203)
        self.assertEqual(split["0"], split["1"])

    def test_canonical_masks_preserve_foreground_without_modifying_raw_files(self):
        from src.data.audit import canonicalize_pair
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_image, source_mask = root / "raw.png", root / "mask.png"
            image = np.full((7, 9, 3), 90, dtype=np.uint8)
            mask = np.zeros((7, 9), dtype=np.uint8)
            mask[2:5, 3:6] = 1
            cv2.imwrite(str(source_image), image)
            cv2.imwrite(str(source_mask), mask)
            original_bytes = source_mask.read_bytes()
            out_image, out_mask = root / "images/out.png", root / "masks/out.png"
            canonicalize_pair(source_image, source_mask, out_image, out_mask)
            result = cv2.imread(str(out_mask), cv2.IMREAD_UNCHANGED)
            self.assertEqual(set(np.unique(result)), {0, 255})
            self.assertEqual(int(np.count_nonzero(result)), 9)
            self.assertEqual(cv2.imread(str(out_image), cv2.IMREAD_UNCHANGED).shape, (7, 9))
            self.assertEqual(source_mask.read_bytes(), original_bytes)

    def test_mismatched_mask_is_rejected_before_writing_training_assets(self):
        from src.data.audit import canonicalize_pair
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cv2.imwrite(str(root / "image.png"), np.zeros((7, 9), dtype=np.uint8))
            cv2.imwrite(str(root / "mask.png"), np.ones((6, 9), dtype=np.uint8))
            with self.assertRaises(ValueError):
                canonicalize_pair(root / "image.png", root / "mask.png", root / "out_i.png", root / "out_m.png")
            self.assertFalse((root / "out_i.png").exists())


if __name__ == "__main__":
    unittest.main()
