"""Protect pairing, train-only selection, and finite-value inference."""
import unittest

import numpy as np
import pandas as pd


class AnalysisV2Tests(unittest.TestCase):
    def test_shifts_pair_by_id_and_leave_zero_baseline_percent_missing(self):
        from src.analysis.dataset_v2 import feature_shifts
        rows = []
        for image_id, baseline in [("a", 0.), ("b", 2.)]:
            for arm, value in [("E0", baseline), ("E1", baseline + 1), ("E2", baseline), ("E3", baseline)]:
                rows.append({"image_id": image_id, "group_id": image_id, "split": "train", "class_label": "benign",
                             "arm": arm, "contrast": value, "speckle_proxy": value,
                             "boundary_sharpness": value, "validity_note": "ok"})
        result = feature_shifts(pd.DataFrame(rows[::-1]))
        a = result[(result.image_id == "a") & (result.arm == "E1")].iloc[0]
        b = result[(result.image_id == "b") & (result.arm == "E1")].iloc[0]
        self.assertEqual(a.delta_contrast, 1.)
        self.assertTrue(np.isnan(a.relative_pct_contrast))
        self.assertEqual(b.relative_pct_contrast, 50.)
        with self.assertRaises(ValueError):
            feature_shifts(pd.DataFrame(rows[:-1]))

    def test_representatives_ignore_test_extremes_and_are_deterministic(self):
        from src.analysis.dataset_v2 import select_representatives
        frame = pd.DataFrame([{"image_id": f"a{i}", "group_id": f"g{i}", "split": "train",
                               "class_label": "benign", "contrast": float(i)} for i in range(9)] +
                             [{"image_id": "test", "group_id": "test", "split": "test",
                               "class_label": "malignant", "contrast": 999.}])
        result, bins = select_representatives(frame)
        self.assertEqual(result.image_id.tolist(), ["a1", "a4", "a7"])
        self.assertEqual(bins["q33"], 8/3)
        self.assertEqual(bins["q67"], 16/3)
        frame.loc[frame.split == "test", "contrast"] = -999.
        again, new_bins = select_representatives(frame.iloc[::-1])
        self.assertEqual(bins, new_bins)
        self.assertEqual(result.image_id.tolist(), again.image_id.tolist())

    def test_class_tests_use_finite_values_and_group_sensitivity(self):
        from src.analysis.dataset_v2 import class_comparisons
        rows = [{"image_id": str(i), "group_id": f"g{i//2}", "split": "train", "class_label": label,
                 "contrast": value, "speckle_proxy": value, "boundary_sharpness": value}
                for i, (label, value) in enumerate([("benign", 1.), ("benign", 1.),
                    ("benign", np.nan), ("malignant", 4.), ("malignant", 5.), ("malignant", 5.)])]
        # Groups must not mix labels in the frozen release; use a clean fixture.
        for r in rows:
            r["group_id"] = r["class_label"] + r["group_id"]
        result = class_comparisons(pd.DataFrame(rows))
        image = result[(result.split == "all") & (result.feature == "contrast") & (result.unit == "image")].iloc[0]
        self.assertEqual(image.n_benign, 2)
        self.assertEqual(image.n_malignant, 3)
        self.assertEqual(image.u_benign, 0.)
        self.assertEqual(image.rank_biserial_benign_minus_malignant, -1.)
        group = result[(result.split == "all") & (result.feature == "contrast") & (result.unit == "content_group_median")].iloc[0]
        self.assertEqual(group.n_benign, 1)
        self.assertEqual(group.n_malignant, 2)


if __name__ == "__main__":
    unittest.main()
