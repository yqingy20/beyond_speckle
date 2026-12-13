import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class FeatureContractTests(unittest.TestCase):
    def test_flat_image_reports_undefined_contrast_without_inventing_a_value(self):
        from src.analysis.features import compute_features
        image = np.full((128, 128), 80, dtype=np.uint8)
        mask = np.zeros_like(image)
        mask[48:80, 48:80] = 255
        result = compute_features(image, mask)
        self.assertTrue(np.isnan(result["contrast"]))
        self.assertIn("low_variance_ring", result["validity_note"])
        self.assertEqual(result["speckle_proxy"], 0.0)
        self.assertEqual(result["boundary_sharpness"], 0.0)

    def test_contrast_uses_the_local_ring_and_leaves_inputs_unchanged(self):
        from src.analysis.features import compute_features
        image = ((np.indices((128, 128)).sum(axis=0) % 2) * 64 + 64).astype(np.uint8)
        mask = np.zeros_like(image)
        mask[48:80, 48:80] = 255
        image[mask > 0] = 32
        original = image.copy()
        first = compute_features(image, mask)
        altered = image.copy()
        altered[:16, :] = 255
        second = compute_features(altered, mask)
        self.assertAlmostEqual(first["contrast"], second["contrast"], places=10)
        self.assertAlmostEqual(first["contrast"], 2.0, delta=.1)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(int(mask.max()), 255)

    def test_feature_bin_cutpoints_do_not_use_validation_or_test_values(self):
        from src.analysis.features import fit_feature_bins
        manifest = [{"image_id": str(i), "split": "train" if i < 3 else "test"} for i in range(4)]
        rows = [{"image_id": str(i), "contrast": x, "speckle_proxy": x, "boundary_sharpness": x}
                for i, x in enumerate([0., 3., 6., 999.])]
        bins = fit_feature_bins(rows, manifest)
        self.assertAlmostEqual(bins["contrast"]["q33"], 2.0)
        self.assertAlmostEqual(bins["contrast"]["q67"], 4.0)
        rows[-1]["contrast"] = -999.
        self.assertEqual(bins, fit_feature_bins(rows, manifest))


class PairedStatisticsTests(unittest.TestCase):
    def test_group_bootstrap_preserves_pairing_and_constant_effect(self):
        from src.analysis.statistics import cluster_bootstrap_ci
        low, high, n_groups = cluster_bootstrap_ci([.2, .2, .2], ["a", "a", "b"], n_bootstrap=200, seed=0)
        self.assertAlmostEqual(low, .2)
        self.assertAlmostEqual(high, .2)
        self.assertEqual(n_groups, 2)

    def test_one_group_does_not_produce_a_misleading_confidence_interval(self):
        from src.analysis.statistics import cluster_bootstrap_ci
        low, high, n_groups = cluster_bootstrap_ci([.1, .3], ["a", "a"], n_bootstrap=200, seed=0)
        self.assertTrue(np.isnan(low) and np.isnan(high))
        self.assertEqual(n_groups, 1)

    def test_incomplete_condition_seed_pairs_are_rejected(self):
        from src.analysis.statistics import validate_metrics
        manifest = [{"image_id": "test_1", "group_id": "g1", "class_label": "benign", "split": "test"}]
        rows = [{"image_id": "test_1", "group_id": "g1", "class_label": "benign", "split": "test",
                 "arm": arm, "seed": 0, "run_id": arm, "dice": .5, "iou": .4,
                 "precision": .6, "recall": .6, "pred_path": "prediction.png"}
                for arm in ["E0", "E1", "E2"]]
        with self.assertRaises(ValueError):
            validate_metrics(pd.DataFrame(rows), manifest, expected_seeds=(0,))

    def test_per_image_deltas_average_matched_seed_differences(self):
        from src.analysis.statistics import validate_metrics, per_image_deltas
        manifest = [{"image_id": "test_1", "group_id": "g1", "class_label": "benign", "split": "test"}]
        rows = []
        for seed, base, gain in [(0, .2, .1), (1, .8, -.1)]:
            for arm, value in [("E0", base), ("E1", base + gain), ("E2", base), ("E3", base)]:
                rows.append({"image_id": "test_1", "group_id": "g1", "class_label": "benign", "split": "test",
                             "arm": arm, "seed": seed, "run_id": f"{arm}_{seed}", "dice": value, "iou": .4,
                             "precision": .6, "recall": .6, "pred_path": "prediction.png"})
        metrics = validate_metrics(pd.DataFrame(rows), manifest, expected_seeds=(0, 1))
        deltas = per_image_deltas(metrics)
        self.assertAlmostEqual(float(deltas.loc[deltas.arm == "E1", "delta_dice"].iloc[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
