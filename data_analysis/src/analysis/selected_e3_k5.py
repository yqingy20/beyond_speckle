"""Image descriptors for the teammate's validation-selected E3, in new tables only."""
from hashlib import sha256
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from src.analysis.dataset_v2 import describe, feature_shifts, strata
from src.analysis.features import FEATURES, compute_features
from src.analysis.scale_invariant_v2 import (
    METRICS, background_regions, compute_supplementary, paired_changes,
    summarize_components,
)
from src.data.preprocess import ARMS, preprocess
from src.analysis.model_source import ModelResults

ALL_METRICS = (*FEATURES, *METRICS)
OUTPUT_NAME = 'selected_e3_k5_20261210'


def selected_preprocess(image, arm):
    """Explicit E3 override; the shared preprocess implementation/defaults stay fixed."""
    if arm == 'E3':
        return preprocess(image, arm, median_ksize=5, clip_limit=2., tile_grid_size=(8, 8))
    return preprocess(image, arm)


def validate_selected_configs(runs):
    selected = [r for r in runs if r['config']['arm'] == 'E3']
    seeds = [r['config']['seed'] for r in selected]
    if len(selected) != 3 or sorted(seeds) != [0, 1, 2]:
        raise ValueError('Expected exactly three selected E3 runs, seeds 0/1/2')
    if any(r['config']['kernel'] != 5 or r['config']['clip'] != 2. for r in selected):
        raise ValueError('Selected E3 must use median 5 and CLAHE clip 2')
    run_ids = [r['run_id'] for r in selected]
    if len(set(run_ids)) != 3:
        raise ValueError('Duplicate selected run IDs')
    return sorted(run_ids)


def replace_e3(source, selected):
    """Replace the E3 rows in a copy; require the same image IDs and metadata."""
    if source.duplicated(['image_id', 'arm']).any() or any(
        set(part.arm) != set(ARMS) for _, part in source.groupby('image_id')
    ):
        raise ValueError('Source must contain one E0–E3 row for each image')
    if selected.image_id.duplicated().any() or not selected.arm.eq('E3').all():
        raise ValueError('Replacement must contain unique E3 rows')
    if set(source.image_id) != set(selected.image_id) or set(source.columns) != set(selected.columns):
        raise ValueError('Replacement images and schema must match the source')
    old = source[source.arm == 'E3'].set_index('image_id')
    new = selected.set_index('image_id').reindex(old.index)
    metadata = ['split', 'class_label', 'group_id', 'image_path', 'mask_path', 'orig_h', 'orig_w']
    for key in metadata:
        if key in old and not old[key].equals(new[key]):
            raise ValueError(f'Replacement changed metadata: {key}')
    return pd.concat([source[source.arm != 'E3'], selected[source.columns]], ignore_index=True)


def summarize(changes, metrics):
    """Image-level paired changes; IQR is dispersion, not a confidence interval."""
    records = []
    for split, label, part in strata(changes):
        for arm, arm_rows in part.groupby('arm', sort=True):
            for metric in metrics:
                delta = arm_rows[f'delta_{metric}']
                finite = delta[np.isfinite(delta)]
                records.append({
                    'split': split, 'class_label': label, 'arm': arm, 'metric': metric,
                    'metric_role': 'primary' if metric in FEATURES else 'supplementary_not_preregistered',
                    **{f'delta_{k}': v for k, v in describe(delta).items()},
                    **{f'relative_pct_{k}': v for k, v in describe(arm_rows[f'relative_pct_{metric}']).items()},
                    'median_baseline': arm_rows[f'baseline_{metric}'].median(),
                    'median_processed': arm_rows[metric].median(),
                    'n_increased': int((finite > 0).sum()),
                    'n_decreased': int((finite < 0).sum()),
                    'n_unchanged': int((finite == 0).sum()),
                })
    return pd.DataFrame(records)


def kernel_changes(old_primary, old_aux, selected_primary, selected_aux):
    frame = selected_primary[selected_primary.arm == 'E3'].copy()
    for metric in ALL_METRICS:
        old = old_primary if metric in FEATURES else old_aux
        new = selected_primary if metric in FEATURES else selected_aux
        old_values = old[old.arm == 'E3'].set_index('image_id')[metric]
        new_values = new[new.arm == 'E3'].set_index('image_id')[metric]
        frame[metric] = frame.image_id.map(new_values)
        frame[f'baseline_{metric}'] = frame.image_id.map(old_values)
        frame[f'delta_{metric}'] = frame[metric] - frame[f'baseline_{metric}']
        denominator = frame[f'baseline_{metric}'].where(frame[f'baseline_{metric}'] != 0)
        frame[f'relative_pct_{metric}'] = 100 * frame[f'delta_{metric}'] / denominator
    return frame


def run(root, model_results):
    """model_results: the model project root (folder containing results/) or its ZIP."""
    root = Path(root).resolve()
    base = root / 'results/analysis_v2'
    out = base / OUTPUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    with ModelResults(model_results) as source:
        source_info = source.describe()
        selection_bytes = source.read('results/selection.json')
        selection = json.loads(selection_bytes)
        if source.read('src/data/preprocess.py') != (root / 'src/data/preprocess.py').read_bytes():
            raise ValueError('Model project preprocessing implementation differs')
    selected_ids = validate_selected_configs(selection['selected'])
    # Check the recorded seed-0 selection against validation scores, never test scores.
    selection_rows = []
    for arm in ARMS:
        candidates = [r for r in selection['candidates'] if r['config']['arm'] == arm]
        winner = max(candidates, key=lambda r: r['best_val'])
        selected = [r for r in selection['selected'] if r['config']['arm'] == arm]
        if len(selected) != 3 or sorted(r['config']['seed'] for r in selected) != [0, 1, 2]:
            raise ValueError(f'Incomplete selected arm: {arm}')
        expected_kernel = 5 if arm == 'E3' else 3
        for record in selected:
            config = record['config']
            if (config['kernel'], config['clip']) != (expected_kernel, 2.):
                raise ValueError(f'Unexpected selected setting: {arm}')
            if (config['kernel'], config['clip']) != (winner['config']['kernel'], winner['config']['clip']):
                raise ValueError(f'Selected setting does not reproduce validation selection: {arm}')
            selection_rows.append({'arm': arm, 'seed': config['seed'], 'run_id': record['run_id'],
                                   'median_kernel': config['kernel'], 'clahe_clip': config['clip'],
                                   'selection_source': 'recorded seed-0 validation Dice',
                                   'selection_winner_run_id': winner['run_id'],
                                   'selection_winner_val_dice': winner['best_val']})
    pd.DataFrame(selection_rows).to_csv(out / 'selected_configuration.csv', index=False)
    manifest = pd.read_csv(root / 'data/manifest.csv')
    primary_old = pd.read_csv(base / 'features_e0_e3.csv')
    aux_old = pd.read_csv(base / 'supplementary_scale_invariant/per_image_metrics.csv')
    if len(manifest) != 615 or set(manifest.image_id) != set(primary_old.image_id):
        raise ValueError('Expected the frozen 615-image cohort')
    primary_rows, aux_rows, checks = [], [], []
    for i, row in enumerate(manifest.to_dict('records'), 1):
        image = cv2.imread(str(root / row['image_path']), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / row['mask_path']), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape != mask.shape:
            raise ValueError(f"Missing or inconsistent pair: {row['image_id']}")
        before = image.copy()
        transformed = selected_preprocess(image, 'E3')
        expected = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(cv2.medianBlur(image, 5))
        if transformed.dtype != np.uint8 or transformed.shape != image.shape:
            raise ValueError('Invalid selected output dtype/geometry')
        if not np.array_equal(transformed, expected) or not np.array_equal(image, before):
            raise ValueError('Wrong operation order or mutated original image')
        primary = compute_features(transformed, mask)
        auxiliary = compute_supplementary(transformed, background_regions(image, mask))
        if abs(primary['boundary_sharpness'] - auxiliary['boundary_gradient']) > 1e-14:
            raise ValueError('Auxiliary boundary numerator differs from the primary definition')
        primary_rows.append({**row, 'arm': 'E3', **primary})
        aux_rows.append({**row, 'arm': 'E3', **auxiliary})
        checks.append({'image_id': row['image_id'], 'height': image.shape[0], 'width': image.shape[1],
                       'dtype': str(transformed.dtype), 'median5_then_clahe_exact': True,
                       'source_unchanged': True, 'selected_pixels_sha256': sha256(transformed.tobytes()).hexdigest(),
                       'boundary_numerator_abs_error': abs(primary['boundary_sharpness'] - auxiliary['boundary_gradient'])})
        if i % 100 == 0 or i == len(manifest):
            print(f'E3 median 5 image descriptors {i}/{len(manifest)}', flush=True)
    primary = replace_e3(primary_old, pd.DataFrame(primary_rows))
    auxiliary = replace_e3(aux_old, pd.DataFrame(aux_rows))
    primary_changes, auxiliary_changes = feature_shifts(primary), paired_changes(auxiliary)
    summary = pd.concat([summarize(primary_changes, FEATURES), summarize(auxiliary_changes, METRICS)], ignore_index=True)
    comparison = kernel_changes(primary_old, aux_old, primary, auxiliary)
    tables = {
        'primary_features_e0_e3_selected': primary,
        'supplementary_features_e0_e3_selected': auxiliary,
        'primary_paired_changes_vs_e0': primary_changes,
        'supplementary_paired_changes_vs_e0': auxiliary_changes,
        'paired_change_summary': summary,
        'e3_k3_vs_k5_changes': comparison,
        'e3_k3_vs_k5_summary': summarize(comparison, ALL_METRICS),
        'supplementary_component_change_summary': summarize_components(auxiliary),
        'pixel_computation_checks': pd.DataFrame(checks),
        'slide_plot_values': summary[(summary.split == 'all') & (summary.class_label == 'all')],
    }
    for name, frame in tables.items():
        frame.to_csv(out / f'{name}.csv', index=False)
    provenance = {
        'date': '2026-12-10', 'purpose': 'Align image-only descriptors with existing validation-selected E3',
        'model_results_source': source_info,
        'selection_json_sha256': sha256(selection_bytes).hexdigest(), 'selected_e3_run_ids': selected_ids,
        'settings': {'E0': 'identity', 'E1': 'median 3', 'E2': 'CLAHE clip 2 grid 8x8',
                     'E3': 'median 5 then CLAHE clip 2 grid 8x8'},
        'opencv': cv2.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
        'cohort_size': len(manifest), 'recomputed_arm': 'E3', 'reused_arms': ['E0', 'E1', 'E2'],
        'test_used_for_parameter_selection': False, 'new_model_training': False,
        'reference_group_for_kernel_comparison': 'old E3 median 3, not E0',
        'native_resolution': True, 'mask': 'original frozen GT, unprocessed',
        'supplementary_support': 'fixed once from E0, shared across all arms',
        'input_sha256': {name: sha256((root / name).read_bytes()).hexdigest() for name in (
            'data/manifest.csv', 'data/metadata/freeze_v1.json', 'src/data/preprocess.py',
            'src/analysis/features.py', 'src/analysis/scale_invariant_v2.py',
            'results/analysis_v2/features_e0_e3.csv',
            'results/analysis_v2/supplementary_scale_invariant/per_image_metrics.csv',
            'results/analysis_v2/representative_train_images.csv')},
        'table_rows': {name: len(frame) for name, frame in tables.items()},
        'missing_primary_values': {name: int(primary[name].isna().sum()) for name in FEATURES},
        'missing_supplementary_values': {name: int(auxiliary[name].isna().sum()) for name in METRICS},
        'pixel_checks_passed': len(checks),
    }
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return out
