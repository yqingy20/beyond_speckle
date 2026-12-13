"""Align only E3 with the validation-selected run, preserving the frozen inputs."""
import unittest

import cv2
import numpy as np
import pandas as pd


class SelectedE3Tests(unittest.TestCase):
    def test_selected_e3_is_median_five_then_clahe_and_e1_stays_three(self):
        from src.analysis.selected_e3_k5 import selected_preprocess
        image=((np.arange(37*43).reshape(37,43)*53)%256).astype(np.uint8)
        before=image.copy()
        actual=selected_preprocess(image,'E3')
        expected=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(cv2.medianBlur(image,5))
        old=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(cv2.medianBlur(image,3))
        np.testing.assert_array_equal(actual,expected)
        self.assertFalse(np.array_equal(actual,old))
        np.testing.assert_array_equal(selected_preprocess(image,'E1'),cv2.medianBlur(image,3))
        np.testing.assert_array_equal(image,before)
        for arm in ['E0','E1','E2','E3']:
            result=selected_preprocess(image,arm)
            self.assertEqual(result.shape,image.shape)
            self.assertEqual(result.dtype,np.uint8)

    def test_replacing_e3_preserves_every_other_arm_and_does_not_mutate_inputs(self):
        from src.analysis.selected_e3_k5 import replace_e3
        source=pd.DataFrame([{'image_id':ident,'arm':arm,'split':'train','group_id':ident,'class_label':'benign','value':1.}
                             for ident in ['a','b'] for arm in ['E0','E1','E2','E3']])
        before=source.copy(deep=True)
        selected=source[source.arm=='E3'].copy();selected['value']=7.
        result=replace_e3(source,selected)
        pd.testing.assert_frame_equal(source,before)
        self.assertTrue(result.loc[result.arm=='E3','value'].eq(7.).all())
        pd.testing.assert_frame_equal(result[result.arm!='E3'].reset_index(drop=True),
                                      source[source.arm!='E3'].reset_index(drop=True))
        with self.assertRaises(ValueError):replace_e3(source,selected.iloc[:1])
        wrong=selected.copy();wrong.loc[wrong.image_id=='a','split']='test'
        with self.assertRaises(ValueError):replace_e3(source,wrong)

    def test_validation_selection_is_read_from_all_three_e3_runs(self):
        from src.analysis.selected_e3_k5 import validate_selected_configs
        runs=[{'run_id':f'E3_k5_c2_s{s}','config':{'arm':'E3','seed':s,'kernel':5,'clip':2.}} for s in [0,1,2]]
        self.assertEqual(validate_selected_configs(runs),['E3_k5_c2_s0','E3_k5_c2_s1','E3_k5_c2_s2'])
        wrong=[dict(r,config=dict(r['config'])) for r in runs];wrong[1]['config']['kernel']=3
        with self.assertRaises(ValueError):validate_selected_configs(wrong)
        with self.assertRaises(ValueError):validate_selected_configs(runs[:2])


if __name__=='__main__':unittest.main()
