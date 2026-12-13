"""Supplementary ratios must cancel gain without changing eligible regions."""
import unittest

import numpy as np
import pandas as pd


class SupplementaryRatioTests(unittest.TestCase):
    def fixture(self):
        y, x = np.indices((96, 96))
        image = (40 + 2*(x % 17) + 3*(y % 13)).astype(np.uint8)
        mask = np.zeros_like(image)
        mask[40:56, 40:56] = 255
        image[mask > 0] = 25
        return image, mask

    def test_global_positive_gain_cancels_in_both_ratios(self):
        from src.analysis.scale_invariant_v2 import background_regions, compute_supplementary
        image, mask = self.fixture()
        regions = background_regions(image, mask)
        first = compute_supplementary(image.astype(float), regions)
        second = compute_supplementary(image.astype(float)*3.25, regions)
        self.assertAlmostEqual(first['background_cv'], second['background_cv'], places=13)
        self.assertAlmostEqual(first['edge_to_texture_ratio'], second['edge_to_texture_ratio'], places=13)
        self.assertAlmostEqual(second['boundary_gradient']/first['boundary_gradient'], 3.25, places=13)
        self.assertAlmostEqual(second['background_patch_gradient_median']/first['background_patch_gradient_median'], 3.25, places=13)

    def test_cv_is_median_of_patch_ratios_and_etr_uses_patch_gradient_median(self):
        from src.analysis.scale_invariant_v2 import aggregate_patch_metrics
        # CVs are .5, .25, .1 -> .25; ratio of median SD to median mean is .2.
        result = aggregate_patch_metrics([10., 100., 200.], [5., 25., 20.], [2., 8., 4.], 12.)
        self.assertEqual(result['background_cv'], .25)
        self.assertEqual(result['background_patch_gradient_median'], 4.)
        self.assertEqual(result['edge_to_texture_ratio'], 3.)

    def test_flat_background_has_missing_ratio_instead_of_an_epsilon_artifact(self):
        from src.analysis.scale_invariant_v2 import background_regions, compute_supplementary
        image = np.full((96,96),80,np.uint8)
        mask = np.zeros_like(image); mask[40:56,40:56]=255
        result = compute_supplementary(image, background_regions(image,mask))
        self.assertEqual(result['background_cv'],0.)
        self.assertTrue(np.isnan(result['edge_to_texture_ratio']))
        self.assertIn('zero_background_gradient', result['validity_note'])

    def test_no_valid_background_or_empty_mask_is_reported_missing(self):
        from src.analysis.scale_invariant_v2 import background_regions, compute_supplementary
        image, mask = self.fixture()
        for special in (np.zeros_like(mask),np.full_like(mask,255)):
            result = compute_supplementary(image, background_regions(image,special))
            self.assertTrue(np.isnan(result['background_cv']))
            self.assertTrue(np.isnan(result['edge_to_texture_ratio']))
            self.assertNotEqual(result['validity_note'],'ok')

    def test_boundary_numerator_matches_main_metric_and_regions_stay_fixed(self):
        from src.analysis.features import compute_features
        from src.analysis.scale_invariant_v2 import background_regions, compute_supplementary
        image,mask=self.fixture(); regions=background_regions(image,mask)
        first=compute_supplementary(image,regions)
        self.assertAlmostEqual(first['boundary_gradient'],compute_features(image,mask)['boundary_sharpness'],places=14)
        altered=np.clip(image.astype(int)-40,0,255).astype(np.uint8)
        second=compute_supplementary(altered,regions)
        self.assertEqual(first['background_patches'],second['background_patches'])
        self.assertEqual(first['background_pixels'],second['background_pixels'])

    def test_paired_changes_reject_incomplete_arms_and_keep_zero_baseline_missing(self):
        from src.analysis.scale_invariant_v2 import paired_changes
        rows=[{'image_id':'a','arm':arm,'split':'train','class_label':'benign','group_id':'g',
               'background_cv':value,'edge_to_texture_ratio':value,'validity_note':'ok'}
              for arm,value in [('E0',0.),('E1',1.),('E2',2.),('E3',3.)]]
        result=paired_changes(pd.DataFrame(rows[::-1]))
        e1=result[result.arm=='E1'].iloc[0]
        self.assertEqual(e1.delta_background_cv,1.)
        self.assertTrue(np.isnan(e1.relative_pct_background_cv))
        with self.assertRaises(ValueError): paired_changes(pd.DataFrame(rows[:-1]))


if __name__=='__main__':
    unittest.main()
