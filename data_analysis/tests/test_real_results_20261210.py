"""Scientific estimands and deterministic selection for the real-results supplement."""
import unittest
import numpy as np
import pandas as pd


class RealResultsTests(unittest.TestCase):
    def test_personal_notebook_has_valid_code_and_labeled_discussion_drafts(self):
        import ast
        import json
        from pathlib import Path
        path=Path(__file__).resolve().parents[1]/'reports/yishan.ipynb'
        if not path.exists():self.skipTest('Report has not been generated')
        book=json.loads(path.read_text())
        for cell in book['cells']:
            source=''.join(cell['source'])
            if cell['cell_type']=='code':ast.parse(source)
        markdown='\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='markdown')
        self.assertEqual(markdown.count('## '),15)
        self.assertGreaterEqual(markdown.count('DRAFT – Yishan to rewrite in own words'),15)

    def test_pairing_averages_matched_seed_differences_before_analysis(self):
        from src.analysis.real_results_20261210 import paired_deltas
        rows = []
        for image, group in [('a', 'g'), ('b', 'h')]:
            for seed in [0, 1, 2]:
                for arm, value in [('E0', [.1, .3, .7][seed]), ('E3', [.3, .2, .9][seed])]:
                    rows.append(dict(image_id=image, group_id=group, class_label='benign',
                                     arm=arm, seed=seed, dice=value, iou=value/2))
        result = paired_deltas(pd.DataFrame(rows), [('E3', 'E0')])
        self.assertEqual(len(result), 4)
        np.testing.assert_allclose(result[result.metric=='dice'].delta, .1)
        np.testing.assert_allclose(result[result.metric=='iou'].delta, .05)
        broken = pd.DataFrame(rows).iloc[:-1]
        with self.assertRaises(ValueError): paired_deltas(broken, [('E3', 'E0')])

    def test_bootstrap_keeps_group_multiplicity_and_image_weighting(self):
        from src.analysis.real_results_20261210 import bootstrap
        values=np.array([0., 0., 1.]); groups=np.array(['a','a','b'])
        got=bootstrap(values, groups, repetitions=5000, seed=19)
        draws=np.random.default_rng(19).integers(2,size=(5000,2))
        expected=np.array([0.,1.])[draws].sum(1)/np.array([2,1])[draws].sum(1)
        self.assertEqual(got['mean_delta'],1/3)
        np.testing.assert_allclose([got['ci95_low'],got['ci95_high']],np.quantile(expected,[.025,.975]))
        self.assertEqual(got['n_groups'],2)
        self.assertEqual(got,bootstrap(values,groups,repetitions=5000,seed=19))

    def test_main_sd_is_across_seed_means(self):
        from src.analysis.real_results_20261210 import main_tables
        rows=[dict(arm='E0',seed=s,image_id=i,group_id=i,class_label='benign',
                   dice=v,iou=v,precision=v,recall=v)
              for s in [0,1,2] for i,v in [('a',s*.1),('b',s*.1+.4)]]
        seeds, summary=main_tables(pd.DataFrame(rows))
        r=summary[(summary.class_label=='all')&(summary.metric=='dice')].iloc[0]
        self.assertAlmostEqual(r['mean'],.3)
        self.assertAlmostEqual(r.seed_sd,.1)
        self.assertEqual(r.n_images,2)

    def test_cases_are_two_per_rule_near_zero_and_distinct_groups(self):
        from src.analysis.real_results_20261210 import select_rule_cases
        d=pd.DataFrame({'image_id':list('abcdefg'),'group_id':list('abccdef'),
                        'class_label':['benign']*7,'delta':[-.3,-.1,0.,.002,.1,.2,.4]})
        got=select_rule_cases(d,n_each=2)
        self.assertEqual(got[got.case_type=='improved'].image_id.tolist(),['g','f'])
        self.assertEqual(got[got.case_type=='worsened'].image_id.tolist(),['a','b'])
        self.assertEqual(got[got.case_type=='near_zero'].image_id.tolist(),['c','e'])
        self.assertFalse(got.group_id.duplicated().any())

    def test_training_cutpoints_ignore_test_feature_values(self):
        from src.analysis.real_results_20261210 import build_cutpoints
        f=pd.DataFrame({'split':['train']*3+['test'], 'contrast':[1.,2.,3.,999.],
                        'background_cv':[.1,.2,.3,999.], 'edge_to_texture_ratio':[1.,2.,3.,999.]})
        frozen={n:{'q33':.4,'q67':.8,'n_train_valid':3} for n in ['contrast','speckle_proxy','boundary_sharpness']}
        cuts=build_cutpoints(f,frozen);f.loc[3,'background_cv']=-999.
        pd.testing.assert_frame_equal(cuts,build_cutpoints(f,frozen))
        self.assertEqual(cuts[cuts.feature=='contrast'].q33.iloc[0],.4)


if __name__=='__main__':unittest.main()
