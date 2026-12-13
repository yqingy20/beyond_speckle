import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import cv2
import numpy as np


class DeliveryTests(unittest.TestCase):
    def test_frozen_source_change_is_rejected_without_mutating_the_file(self):
        from src.data.release import write_release_text, preflight_release
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data/metadata").mkdir(parents=True)
            target = root / "asset.py"
            target.write_text("original")
            freeze = {"files": {"asset.py": hashlib.sha256(b"original").hexdigest()}}
            (root / "data/metadata/freeze_v1.json").write_text(json.dumps(freeze))
            with self.assertRaises(ValueError):
                write_release_text(root, target, "changed")
            self.assertEqual(target.read_text(), "original")
            with self.assertRaises(ValueError):
                preflight_release(root, {"asset.py": "changed"})
            self.assertEqual(target.read_text(), "original")

    def test_every_prediction_is_validated_including_unselected_seeds(self):
        from src.analysis.cases import validate_predictions
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cv2.imwrite(str(root / "good.png"), np.zeros((7, 9), dtype=np.uint8))
            cv2.imwrite(str(root / "bad.png"), np.zeros((6, 9), dtype=np.uint8))
            manifest = [{"image_id": "a", "orig_h": 7, "orig_w": 9}]
            metrics = pd.DataFrame([{"image_id": "a", "seed": 0, "pred_path": "good.png"},
                                    {"image_id": "a", "seed": 2, "pred_path": "bad.png"}])
            with self.assertRaises(ValueError):
                validate_predictions(root, metrics, manifest)

    def test_modified_delivery_asset_fails_integrity_verification(self):
        from src.data.verify import verify_handoff
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data/metadata").mkdir(parents=True)
            (root / "asset.py").write_text("changed")
            freeze = {"files": {"asset.py": hashlib.sha256(b"original").hexdigest()}}
            (root / "data/metadata/freeze_v1.json").write_text(json.dumps(freeze))
            with self.assertRaises(ValueError):
                verify_handoff(root)

    def test_case_selection_covers_low_high_and_typical_effects(self):
        from src.analysis.cases import select_cases
        deltas = pd.DataFrame([
            {"image_id": "a", "arm": "E1", "delta_dice": -.1},
            {"image_id": "b", "arm": "E1", "delta_dice": 0.},
            {"image_id": "c", "arm": "E1", "delta_dice": .2},
        ])
        selected = select_cases(deltas)
        got = dict(zip(selected.case_type, selected.image_id))
        self.assertEqual(got, {"lowest_delta": "a", "highest_delta": "c", "typical_delta": "b"})
        pd.testing.assert_frame_equal(selected, select_cases(deltas.iloc[::-1]))


if __name__ == "__main__":
    unittest.main()
