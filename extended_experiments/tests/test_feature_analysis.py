"""Synthetic-only contracts for selection-locked retraining adapters."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import numpy as np
import pandas as pd


def locked_fixture(root, seeds=(0, 2, 4)):
    base = Path(root) / 'results_v2'
    (base / 'eval').mkdir(parents=True)
    configs = [dict(arm=a, kernel=3, clip=2.) for a in ('E0', 'E1', 'E2', 'E3')]
    runs = [dict(run_id=f'{a}_k3_c2_s{s}', config=dict(arm=a, kernel=3, clip=2., seed=s))
            for a in ('E0', 'E1', 'E2', 'E3') for s in seeds]
    lock = dict(protocol_version=2, recipe={}, selection_seeds=[0, 2], final_seeds=list(seeds),
                candidates=runs, selected_configs=configs)
    lock['payload_sha256'] = sha256(json.dumps(lock, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    raw = (json.dumps(lock, indent=2) + '\n').encode()
    (base / 'selection_locked.json').write_bytes(raw)
    digest = sha256(raw).hexdigest()
    (base / 'selection_locked.sha256').write_text(digest + '  selection_locked.json\n')
    selection = dict(candidates=runs, selected=runs, evaluated=runs, selection_locked_sha256=digest)
    (base / 'selection.json').write_text(json.dumps(selection))
    (base / 'eval/per_image_metrics.csv').write_text('image_id,split\nx,test\n')
    return lock, selection


class RetrainAdapterTests(unittest.TestCase):
    def test_directory_and_zip_subdir_preserve_legacy_relative_reads(self):
        from src.analysis.model_source import ModelResults
        with tempfile.TemporaryDirectory() as tmp:
            locked_fixture(tmp)
            with ModelResults(tmp, results_subdir='results_v2') as source:
                self.assertEqual(source.results_path('selection.json'), 'results_v2/selection.json')
                self.assertEqual(source.selection_lock()['final_seeds'], [0, 2, 4])
                self.assertIn(b'image_id', source.read('results_v2/eval/per_image_metrics.csv'))
            archive = Path(tmp) / 'model.zip'
            with zipfile.ZipFile(archive, 'w') as zipped:
                for p in (Path(tmp) / 'results_v2').rglob('*'):
                    if p.is_file(): zipped.write(p, 'project/' + p.relative_to(tmp).as_posix())
            with ModelResults(archive, results_subdir='results_v2') as source:
                self.assertEqual(source.selection_lock()['selected_configs'][3]['kernel'], 3)

    def test_lock_bytes_payload_and_selection_binding_are_checked(self):
        from src.analysis.model_source import ModelResults
        for change in ('bytes', 'payload', 'selection'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                locked_fixture(tmp)
                base = Path(tmp) / 'results_v2'
                if change == 'bytes':
                    with (base / 'selection_locked.json').open('a') as f: f.write(' ')
                elif change == 'payload':
                    lock = json.loads((base / 'selection_locked.json').read_text()); lock['final_seeds'] = [0]
                    raw = json.dumps(lock).encode(); (base / 'selection_locked.json').write_bytes(raw)
                    (base / 'selection_locked.sha256').write_text(sha256(raw).hexdigest())
                else:
                    selection = json.loads((base / 'selection.json').read_text()); selection['selection_locked_sha256'] = 'bad'
                    (base / 'selection.json').write_text(json.dumps(selection))
                with ModelResults(tmp, results_subdir='results_v2') as source:
                    with self.assertRaises(ValueError): source.selection_lock()

    def test_locked_e3_kernel_and_seeds_are_dynamic_but_legacy_default_is_retained(self):
        from src.analysis.selected_pipeline import selected_preprocess, validate_selected_configs
        with tempfile.TemporaryDirectory() as tmp:
            lock, selection = locked_fixture(tmp)
            self.assertEqual(len(validate_selected_configs(selection['selected'], selection_lock=lock)), 3)
            e3 = [r for r in selection['selected'] if r['config']['arm'] == 'E3']
            self.assertEqual(len(validate_selected_configs(e3, selection_lock=lock)), 3)
            image = ((np.arange(37 * 43).reshape(37, 43) * 53) % 256).astype(np.uint8)
            actual = selected_preprocess(image, 'E3', selection_lock=lock)
            expected = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(cv2.medianBlur(image, 3))
            np.testing.assert_array_equal(actual, expected)

    def test_grid_rows_are_filtered_by_selected_run_id_before_pair_validation(self):
        from src.analysis.statistics import validate_metrics
        with tempfile.TemporaryDirectory() as tmp:
            lock, selection = locked_fixture(tmp)
            manifest = [dict(image_id='x', group_id='g', class_label='benign', split='test')]
            rows = [dict(image_id='x', group_id='g', class_label='benign', split='test',
                         arm=r['config']['arm'], seed=r['config']['seed'], run_id=r['run_id'],
                         kernel=3, clip=2., dice=.5, iou=.4, precision=.6, recall=.6, pred_path='p.png')
                    for r in selection['selected']]
            rows.append(dict(rows[-1], run_id='E3_k5_c2_s4', kernel=5, dice=.9))
            data = validate_metrics(pd.DataFrame(rows), manifest, selection_lock=lock,
                                    selected_runs=selection['selected'])
            self.assertEqual(len(data), 12)
            self.assertNotIn('E3_k5_c2_s4', data.run_id.tolist())
            wrong = [dict(r) for r in rows]; wrong[0]['run_id'] = 'unselected'
            with self.assertRaises(ValueError):
                validate_metrics(pd.DataFrame(wrong), manifest, selection_lock=lock,
                                 selected_runs=selection['selected'])

    def test_primary_nine_tests_share_holm_family_and_have_both_units(self):
        from src.analysis.real_results_v2 import feature_tables
        rows = [dict(image_id=f'i{i}', group_id=f'g{i // 2}', class_label='benign',
                     comparison=f'{arm}-E0', metric='dice', analysis_role='primary',
                     delta=float((i * j + 3) % 7) / 10)
                for j, arm in enumerate(('E1', 'E2', 'E3'), 1) for i in range(8)]
        features = pd.DataFrame([dict(image_id=f'i{i}', split='test', contrast=i,
                                     speckle_proxy=(i * 3) % 7, boundary_sharpness=(i * 5) % 9)
                                 for i in range(8)])
        frozen = {f: dict(q33=2., q67=5., n_train_valid=10)
                  for f in ('contrast', 'speckle_proxy', 'boundary_sharpness')}
        tables = feature_tables(pd.DataFrame(rows), features, frozen, repetitions=20)
        corr = tables['feature_correlations']
        self.assertEqual(corr.groupby('unit').size().to_dict(), {'content_group_mean': 9, 'image': 9})
        self.assertTrue(corr.holm_family_size.eq(9).all())
        self.assertTrue(set(corr.comparison) == {'E1-E0', 'E2-E0', 'E3-E0'})
        wide = tables['feature_correlations_side_by_side']
        self.assertIn('E1-E0_spearman_rho', wide)
        self.assertIn('E2-E0_spearman_rho', wide)
        self.assertTrue(tables['train_cutpoints'].source.str.contains('frozen').all())

    def test_image_and_equal_group_effects_have_separate_seed_intervals(self):
        from src.analysis.real_results_v2 import paired_effects, seed_interval
        rows = [dict(image_id=f'i{i}', group_id='g0' if i < 2 else 'g1',
                     class_label='benign', seed=s, arm=a, dice=.2+(.3 if a != 'E0' and i == 2 else 0),
                     iou=.1+(.2 if a != 'E0' and i == 2 else 0))
                for i in range(3) for s in (0, 2, 4) for a in ('E0', 'E1', 'E2', 'E3')]
        _, effects = paired_effects(pd.DataFrame(rows), repetitions=100)
        part = effects[(effects.comparison == 'E1-E0') & (effects.metric == 'dice') & (effects.class_label == 'all')].set_index('unit')
        self.assertAlmostEqual(part.loc['image', 'mean_delta'], .1)
        self.assertAlmostEqual(part.loc['content_group_mean', 'mean_delta'], .15)
        self.assertAlmostEqual(part.loc['image', 'seed_mean_delta'], .1)
        interval = seed_interval([.1, .2, .3])
        self.assertAlmostEqual(interval['seed_mean_delta'], .2)
        self.assertLess(interval['seed_t_ci95_low'], .1)
        self.assertGreater(interval['seed_t_ci95_high'], .3)

    def test_synthetic_pipeline_has_all_seed_cases_and_does_not_change_inputs(self):
        from src.analysis.real_results_v2 import run, RATIOS
        from src.analysis.cases import case_score_table
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'Yishan'; model = Path(tmp) / 'Qingyu'
            (root / 'data').mkdir(parents=True)
            (root / 'results/analysis').mkdir(parents=True)
            (root / 'results/analysis_v2').mkdir(parents=True)
            lock, selection = locked_fixture(model)
            manifest, features, metrics = [], [], []
            truth = np.zeros((8, 8), np.uint8); truth[2:4, 2:4] = 255
            pixel_ids = np.flatnonzero(truth)
            for i in range(8):
                ident = f'i{i}'
                image_path = f'data/{ident}.png'; mask_path = f'data/{ident}_mask.png'
                cv2.imwrite(str(root / image_path), np.arange(64, dtype=np.uint8).reshape(8, 8))
                cv2.imwrite(str(root / mask_path), truth)
                row = dict(image_id=ident, group_id=f'g{i}', class_label='benign' if i % 2 else 'malignant',
                           split='test', image_path=image_path, mask_path=mask_path, orig_h=8, orig_w=8)
                manifest.append(row)
                features.append(dict(row, contrast=i, speckle_proxy=(i*3)%7, boundary_sharpness=(i*5)%9))
                for record in selection['selected']:
                    c = record['config']; arm = c['arm']
                    count = (4 if i < 2 else 0 if i < 4 else 2) if arm == 'E3' else 2
                    pred = np.zeros_like(truth); pred.flat[pixel_ids[:count]] = 255
                    path = f"results_v2/eval/{record['run_id']}_{ident}.png"
                    cv2.imwrite(str(model / path), pred)
                    metrics.append(dict(image_id=ident, group_id=row['group_id'], class_label=row['class_label'],
                                        split='test', arm=arm, seed=c['seed'], run_id=record['run_id'],
                                        kernel=3, clip=2., dice=2*count/(count+4), iou=count/4,
                                        precision=float(count > 0), recall=count/4, pred_path=path))
            pd.DataFrame(manifest).to_csv(root / 'data/manifest.csv', index=False)
            pd.DataFrame(features).to_csv(root / 'results/analysis_v2/original_features.csv', index=False)
            auxiliary = root / 'results/analysis_v2/supplementary_scale_invariant'
            auxiliary.mkdir()
            pd.DataFrame([dict(image_id=f'i{i}', arm='E0',
                               **{name: float((i * (j + 2) + 1) % 11) for j, name in enumerate(RATIOS)})
                          for i in range(8)]).to_csv(auxiliary / 'per_image_metrics.csv', index=False)
            frozen = {f: dict(q33=2., q67=5., n_train_valid=10)
                      for f in ('contrast', 'speckle_proxy', 'boundary_sharpness')}
            (root / 'results/analysis/feature_bins_train.json').write_text(json.dumps(frozen))
            manifest_hash = sha256((root / 'data/manifest.csv').read_bytes()).hexdigest()
            for record in selection['selected']: record['config']['manifest'] = manifest_hash
            lock.pop('payload_sha256'); lock['payload_sha256'] = sha256(json.dumps(lock, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            raw = (json.dumps(lock, indent=2)+'\n').encode(); base = model / 'results_v2'
            (base / 'selection_locked.json').write_bytes(raw); digest = sha256(raw).hexdigest()
            (base / 'selection_locked.sha256').write_text(digest)
            selection['selection_locked_sha256'] = digest
            (base / 'selection.json').write_text(json.dumps(selection))
            # An unselected grid arm/seed duplicate must never enter a primary table.
            metrics.append(dict(metrics[-1], run_id='E3_k5_c2_s4', kernel=5))
            pd.DataFrame(metrics).to_csv(base / 'eval/per_image_metrics.csv', index=False)
            immutable = {p: sha256(p.read_bytes()).hexdigest() for tree in (root, model) for p in tree.rglob('*') if p.is_file()}
            out = run(root, model, repetitions=20)
            self.assertTrue((out / 'figures/cases.pdf').is_file())
            self.assertTrue((out / 'figures/paired_effects.pdf').is_file())
            self.assertTrue((out / 'figures/feature_correlations.pdf').is_file())
            scores = pd.read_csv(out / 'case_all_seed_scores.csv')
            self.assertEqual(len(scores), 6*4*3)
            self.assertEqual(set(scores.seed), {0, 2, 4})
            self.assertTrue(scores[scores.displayed_overlay].seed.eq(0).all())
            self.assertEqual(len(pd.read_csv(out / 'test_metrics_with_config.csv')), 8*4*3)
            protocol = json.loads((out / 'statistical_protocol.json').read_text())
            self.assertEqual(protocol['final_seeds'], [0, 2, 4])
            self.assertFalse(protocol['model_inference_performed'])
            correlations = pd.read_csv(out / 'supplementary_feature_correlations.csv')
            self.assertTrue(correlations.holm_family_size.eq(6).all())
            from src.analysis.multiple_testing import holm
            for _, part in correlations.groupby('unit'):
                raw_p = part.exploratory_p.to_numpy()
                expected = holm(np.where(np.isfinite(raw_p), raw_p, 1.))
                np.testing.assert_allclose(part.p_holm_within_family_unit,
                                           np.where(np.isfinite(raw_p), expected, np.nan))
            self.assertEqual(immutable, {p: sha256(p.read_bytes()).hexdigest() for p in immutable})
            with self.assertRaises(ValueError): run(root, model, output='results/analysis_v2/real_results_20261210')


if __name__ == '__main__': unittest.main()
