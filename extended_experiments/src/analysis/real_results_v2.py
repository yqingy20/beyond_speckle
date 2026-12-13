"""Selection-locked retraining tables using Yishan's immutable E0 descriptors.

This module reads delivered predictions only. It never trains, executes model
code, selects a configuration using test scores, or recomputes primary features.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from src.analysis.cases import case_score_table, plot_cases
from src.analysis.multiple_testing import holm
from src.analysis.features import FEATURES
from src.analysis.model_source import ModelResults, validate_locked_runs
from src.analysis.paired_helpers import (
    BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED, RATIOS, bootstrap,
    correlations, main_tables, paired_deltas, select_rule_cases,
)
from src.analysis.statistics import METRIC_COLUMNS, validate_metrics


def seed_interval(values):
    """Student t interval on matched seed means, separate from image sampling."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Seed interval requires finite matched seed effects')
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
    half = float(t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values))) if len(values) > 1 else np.nan
    return dict(seed_mean_delta=mean, seed_sd=sd, seed_t_ci95_low=mean-half,
                seed_t_ci95_high=mean+half, n_seeds=len(values))


def paired_effects(metrics, repetitions=BOOTSTRAP_REPETITIONS):
    """Image bootstrap and seed t CIs together; equal-group sensitivity beside them."""
    deltas = paired_deltas(metrics)
    records = []
    for (metric, comparison, role), part in deltas.groupby(['metric', 'comparison', 'analysis_role'], sort=True):
        treatment, comparator = comparison.split('-')
        for label in ('all', 'benign', 'malignant'):
            p = part if label == 'all' else part[part.class_label == label]
            m = metrics if label == 'all' else metrics[metrics.class_label == label]
            if p.empty:
                continue
            paired = m.pivot(index=['image_id', 'group_id', 'seed'], columns='arm', values=metric)
            seed_effect = (paired[treatment] - paired[comparator]).rename('delta').reset_index()
            for unit in ('image', 'content_group_mean'):
                if unit == 'image':
                    values, ids = p.delta, p.image_id
                    seed_means = seed_effect.groupby('seed').delta.mean()
                else:
                    group = p.groupby('group_id').delta.mean()
                    values, ids = group.to_numpy(), group.index
                    seed_means = seed_effect.groupby(['seed', 'group_id']).delta.mean().groupby('seed').mean()
                ci = bootstrap(values, ids, repetitions=repetitions)
                records.append(dict(metric=metric, comparison=comparison, analysis_role=role,
                                    class_label=label, unit=unit, mean_delta=ci['mean_delta'],
                                    image_bootstrap_ci95_low=ci['ci95_low'], image_bootstrap_ci95_high=ci['ci95_high'],
                                    n_images=len(p), n_groups=p.group_id.nunique(), n_resampling_units=len(values),
                                    **seed_interval(seed_means), repetitions=repetitions, rng_seed=BOOTSTRAP_SEED))
    return deltas, pd.DataFrame(records)


def fixed_family_correlations(data, feature_names, family, family_size):
    """Undefined tests retain their prespecified place in each Holm family."""
    result = correlations(data, feature_names, family)
    result['holm_family_size'] = family_size
    for _, index in result.groupby('unit').groups.items():
        if len(index) != family_size:
            raise ValueError('Correlation rows differ from the prespecified family size')
        p = result.loc[index, 'exploratory_p'].to_numpy()
        adjusted = holm(np.where(np.isfinite(p), p, 1.))
        result.loc[index, 'p_holm_within_family_unit'] = np.where(np.isfinite(p), adjusted, np.nan)
    return result


def feature_tables(deltas, features, frozen, repetitions=BOOTSTRAP_REPETITIONS):
    """Exactly nine primary Spearman tests per unit; frozen train tertiles only."""
    primary = deltas[(deltas.metric == 'dice') & (deltas.analysis_role == 'primary')]
    if set(primary.comparison) != {'E1-E0', 'E2-E0', 'E3-E0'}:
        raise ValueError('Feature family requires all three comparisons against E0')
    assoc = primary.merge(features[['image_id', *FEATURES]], on='image_id', how='left', validate='many_to_one')
    corr = fixed_family_correlations(assoc, FEATURES, 'original_primary_features_9_tests', 9)
    corr['descriptor_source'] = 'immutable original E0 features; original feature definition'
    values = ['spearman_rho', 'exploratory_p', 'p_holm_within_family_unit', 'n']
    wide = corr.pivot(index=['feature', 'unit'], columns='comparison', values=values)
    wide.columns = [f'{comparison}_{field}' for field, comparison in wide.columns]
    wide = wide.reset_index()
    cuts = pd.DataFrame([dict(feature=f, **frozen[f], source='original frozen results/analysis/feature_bins_train.json')
                         for f in FEATURES])
    ranges = []
    for comparison, part in assoc.groupby('comparison', sort=True):
        for unit in ('image', 'content_group_mean'):
            data = part if unit == 'image' else part.groupby('group_id')[['delta', *FEATURES]].mean().reset_index()
            for cut in cuts.itertuples():
                if cut.q33 is None or cut.q67 is None or not np.isfinite([cut.q33, cut.q67]).all():
                    continue
                valid = data[np.isfinite(data[cut.feature])]
                levels = np.where(valid[cut.feature] <= cut.q33, 'low', np.where(valid[cut.feature] <= cut.q67, 'medium', 'high'))
                for level in ('low', 'medium', 'high'):
                    p = valid[levels == level]
                    result = bootstrap(p.delta, p.group_id if unit != 'image' else p.image_id, repetitions=repetitions)
                    ranges.append(dict(comparison=comparison, feature=cut.feature, unit=unit, level=level,
                                       q33=cut.q33, q67=cut.q67, descriptor_role='primary',
                                       **result, exploratory=True))
    return dict(feature_delta_inputs=assoc, feature_correlations=corr,
                feature_correlations_side_by_side=wide, train_cutpoints=cuts,
                feature_stratified_effects=pd.DataFrame(ranges))


def robustness_tables(metrics, deltas):
    failure = metrics.groupby(['run_id', 'arm', 'seed', 'kernel', 'clip']).agg(
        n_images=('image_id', 'size'), failure_count=('dice', lambda x: int((x < .05).sum())),
        failure_rate=('dice', lambda x: float((x < .05).mean()))).reset_index()
    trimmed, influential = [], []
    for comparison, p in deltas[(deltas.metric == 'dice') & (deltas.analysis_role == 'primary')].groupby('comparison'):
        ordered = p.assign(abs_delta=p.delta.abs()).sort_values(['abs_delta', 'image_id'], ascending=[False, True])
        for removed in (0, 2, 5):
            retained = ordered.iloc[removed:]
            trimmed.append(dict(comparison=comparison, removed_largest_absolute_effects=removed,
                                n_retained=len(retained), mean_delta=retained.delta.mean(),
                                excluded_image_ids=';'.join(ordered.head(removed).image_id)))
        top = ordered.head(5).copy(); top['influence_rank'] = np.arange(1, len(top) + 1)
        influential.append(top)
    largest = pd.concat(influential, ignore_index=True)
    scores = largest[['comparison', 'image_id', 'influence_rank', 'delta']].merge(
        metrics, on='image_id', validate='many_to_many')
    scores = scores[scores.arm.eq('E0') | scores.arm.eq(scores.comparison.str[:2])]
    return dict(run_failure_rates=failure, trimmed_paired_effects=pd.DataFrame(trimmed),
                influential_images=largest, influential_images_all_seed_scores=scores)


def validate_frozen_features(features, manifest):
    if features.image_id.duplicated().any() or set(features.image_id) != set(manifest.image_id):
        raise ValueError('Immutable original features must match the frozen manifest cohort')
    if 'arm' in features and not features.arm.eq('E0').all():
        raise ValueError('Primary descriptors must be original E0 only')
    truth = manifest.set_index('image_id')
    for key in ('group_id', 'class_label', 'split'):
        if not np.array_equal(features[key].to_numpy(), features.image_id.map(truth[key]).to_numpy()):
            raise ValueError(f'Original feature metadata mismatch: {key}')
    if not set(FEATURES).issubset(features):
        raise ValueError('Missing immutable primary descriptors')


def prediction_checks(root, metrics, manifest, read):
    """Replay delivered PNG metrics at native resolution without any inference."""
    truth, masks, checks = manifest.set_index('image_id'), {}, []
    for row in metrics.itertuples(index=False):
        if row.image_id not in truth.index:
            raise ValueError('Metric ID absent from frozen manifest')
        m = truth.loc[row.image_id]
        if any(getattr(row, key) != m[key] for key in ('split', 'group_id', 'class_label')):
            raise ValueError('Metric metadata disagrees with frozen manifest')
        if row.image_id not in masks:
            mask = cv2.imread(str(root / m.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (int(m.orig_h), int(m.orig_w)):
                raise ValueError('Invalid native ground-truth mask')
            masks[row.image_id] = mask > 0
        gt = masks[row.image_id]
        pred = cv2.imdecode(np.frombuffer(read(row.pred_path), np.uint8), cv2.IMREAD_UNCHANGED)
        if pred is None or pred.dtype != np.uint8 or pred.shape != gt.shape or not np.isin(pred, [0, 255]).all():
            raise ValueError('Invalid native-resolution 0/255 prediction')
        positive = pred > 0
        tp, fp, fn = int((positive & gt).sum()), int((positive & ~gt).sum()), int((~positive & gt).sum())
        scores = [2*tp/max(1, 2*tp+fp+fn), tp/max(1, tp+fp+fn), tp/max(1, tp+fp), tp/max(1, tp+fn)]
        error = max(abs(getattr(row, k)-v) for k, v in zip(METRIC_COLUMNS, scores))
        if error > 1e-12:
            raise ValueError('Delivered prediction metrics disagree with CSV')
        checks.append(dict(image_id=row.image_id, run_id=row.run_id, arm=row.arm,
                           seed=row.seed, split=row.split, max_abs_metric_error=error,
                           pred_path=row.pred_path))
    return pd.DataFrame(checks)


def factual_summary(main, effects, correlations_frame):
    """Machine-readable factual results, without interpretation or report prose."""
    rows = []
    for row in main[(main.class_label == 'all') & (main.metric == 'dice')].itertuples():
        rows.append(dict(category='test_dice', key=row.arm, value=row.mean, seed_sd=row.seed_sd))
    for row in effects[(effects.metric == 'dice') & (effects.class_label == 'all')].itertuples():
        rows.append(dict(category='paired_dice', key=f'{row.comparison}/{row.unit}', value=row.mean_delta,
                         ci95_low=row.image_bootstrap_ci95_low, ci95_high=row.image_bootstrap_ci95_high,
                         bootstrap_ci_excludes_zero=bool(row.image_bootstrap_ci95_low > 0 or row.image_bootstrap_ci95_high < 0),
                         seed_t_ci95_low=row.seed_t_ci95_low, seed_t_ci95_high=row.seed_t_ci95_high))
    for row in correlations_frame.itertuples():
        rows.append(dict(category='feature_spearman', key=f'{row.comparison}/{row.feature}/{row.unit}',
                         value=row.spearman_rho, p_holm=row.p_holm_within_family_unit))
    return pd.DataFrame(rows)


def result_figures(tables, out):
    """Report-ready static figures drawn solely from the traceable CSV tables."""
    effects = tables['paired_effects']
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    primary = effects[(effects.metric == 'dice') & (effects.class_label == 'all') & (effects.unit == 'image')]
    x = np.arange(len(primary))
    ax.errorbar(x, primary.mean_delta, yerr=np.array([primary.mean_delta-primary.image_bootstrap_ci95_low,
                                                   primary.image_bootstrap_ci95_high-primary.mean_delta]), fmt='o', capsize=3)
    ax.axhline(0, color='.5', lw=.8); ax.set_xticks(x, primary.comparison)
    ax.set_ylabel('Seed-averaged Dice difference'); ax.set_title('Image bootstrap 95% intervals')
    fig.tight_layout(); fig.savefig(out / 'figures/paired_effects.pdf'); plt.close(fig)
    corr = tables['feature_correlations']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), squeeze=False, sharey=True, layout='constrained')
    for ax, unit in zip(axes[0], ('image', 'content_group_mean')):
        values = corr[corr.unit == unit].pivot(index='feature', columns='comparison', values='spearman_rho')
        im = ax.imshow(values, vmin=-1, vmax=1, cmap='coolwarm', aspect='auto')
        ax.set_xticks(range(len(values.columns)), values.columns, fontsize=8)
        ax.set_yticks(range(len(values.index)), values.index, fontsize=8)
        ax.set_title(unit.replace('_', ' '), fontsize=9)
        for y in range(len(values.index)):
            for x in range(len(values.columns)):
                ax.text(x, y, f'{values.iloc[y, x]:.2f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Spearman rho', shrink=.7, pad=.03)
    fig.savefig(out / 'figures/feature_correlations.pdf', bbox_inches='tight'); plt.close(fig)


def run(root, model_results, results_subdir='results_v2', output=None, *, repetitions=BOOTSTRAP_REPETITIONS):
    root = Path(root).resolve()
    output = Path(output) if output is not None else Path('results/analysis_v2/real_results_v2')
    out = (root / output).resolve()
    protected = ('results/analysis', 'results/analysis_v2/real_results_20261210',
                 'results/analysis_v2/selected_e3_k5_20261210')
    if any(out.is_relative_to(root / name) or (root / name).is_relative_to(out) for name in protected):
        raise ValueError('Retraining analysis cannot overwrite frozen or legacy outputs')
    manifest_path = root / 'data/manifest.csv'
    manifest = pd.read_csv(manifest_path)
    feature_path = root / 'results/analysis_v2/original_features.csv'
    features = pd.read_csv(feature_path); validate_frozen_features(features, manifest)
    cut_path = root / 'results/analysis/feature_bins_train.json'
    frozen = json.loads(cut_path.read_bytes())
    inputs = []
    with ModelResults(model_results, results_subdir=results_subdir) as source:
        lock = source.selection_lock()
        selection = json.loads(source.read(source.results_path('selection.json')))
        run_map = validate_locked_runs(selection['selected'], lock)
        manifest_hash = sha256(manifest_path.read_bytes()).hexdigest()
        if any(r['config'].get('manifest') != manifest_hash for r in run_map.values()):
            raise ValueError('Selected run used another frozen manifest')
        def read(rel):
            raw = source.read(rel)
            inputs.append(dict(source='model_results', path=rel, bytes=len(raw), sha256=sha256(raw).hexdigest()))
            return raw
        raw = read(source.results_path('eval/per_image_metrics.csv'))
        metrics = pd.read_csv(io.BytesIO(raw))
        test = validate_metrics(metrics, manifest.to_dict('records'), selection_lock=lock, selected_runs=selection['selected'])
        selected_metrics = metrics[metrics.run_id.isin(run_map)].copy()
        evaluated = {r['run_id'] for r in selection.get('evaluated', [])}
        if not set(run_map).issubset(evaluated):
            raise ValueError('Selected final runs have not all been evaluated')
        # This validates CSV-to-PNG agreement; it does not execute a network.
        checks = prediction_checks(root, selected_metrics, manifest, read)
        seeds, main = main_tables(test)
        deltas, effects = paired_effects(test, repetitions=repetitions)
        def run_row(record):
            return dict(run_id=record['run_id'], **record['config'],
                        **{k: record[k] for k in ('best_epoch', 'best_val', 'checkpoint_sha256') if k in record})
        tables = dict(selected_configurations=pd.DataFrame([run_row(r) for r in run_map.values()]),
                      selection_candidate_runs=pd.DataFrame([run_row(r) for r in lock['candidates']]),
                      selection_candidate_summary=pd.DataFrame(lock.get('candidate_summary', [])),
                      per_image_metrics_with_config=selected_metrics, test_metrics_with_config=test,
                      main_by_seed=seeds, main_summary=main, per_image_paired_deltas=deltas,
                      paired_effects=effects, prediction_metric_checks=checks, original_features_yishan=features)
        tables.update(feature_tables(deltas, features, frozen, repetitions=repetitions))
        tables.update(robustness_tables(test, deltas))
        # E0 ratio descriptors retain a separate supplementary family and files.
        aux_path = root / 'results/analysis_v2/supplementary_scale_invariant/per_image_metrics.csv'
        if aux_path.is_file():
            aux = pd.read_csv(aux_path); aux = aux[aux.arm == 'E0'][['image_id', *RATIOS]]
            if aux.image_id.duplicated().any() or set(aux.image_id) != set(manifest.image_id):
                raise ValueError('Supplementary E0 descriptors do not match cohort')
            assoc = deltas[(deltas.metric == 'dice') & (deltas.analysis_role == 'primary')].merge(aux, on='image_id', validate='many_to_one')
            tables['supplementary_feature_delta_inputs'] = assoc
            tables['supplementary_feature_correlations'] = fixed_family_correlations(assoc, RATIOS, 'supplementary_6_tests', 6)
        cases = select_rule_cases(deltas[(deltas.metric == 'dice') & (deltas.comparison == 'E3-E0')])
        display_seed = 0 if 0 in lock['final_seeds'] else min(lock['final_seeds'])
        cases['display_seed'] = display_seed
        all_scores = case_score_table(test, cases, representative_seed=display_seed)
        tables['selected_cases'] = cases; tables['case_all_seed_scores'] = all_scores
        tables['factual_summary'] = factual_summary(main, effects, tables['feature_correlations'])
        # No output directory is created until lock, descriptors, pairs and PNGs validate.
        for folder in ('inputs', 'figures', 'cases'):
            (out / folder).mkdir(parents=True, exist_ok=True)
        for name in ('selection.json', 'selection_locked.json', 'selection_locked.sha256'):
            (out / 'inputs' / name).write_bytes(read(source.results_path(name)))
        (out / 'inputs/per_image_metrics.csv').write_bytes(raw)
        (out / 'inputs/original_feature_bins_train.json').write_bytes(cut_path.read_bytes())
        for name, frame in tables.items():
            frame.to_csv(out / f'{name}.csv', index=False)
        figure = plot_cases(root, manifest.to_dict('records'), test, cases, out / 'figures/cases.pdf',
                            representative_seed=display_seed, prediction_reader=read, label_all_seeds=True)
        # Reserve explicit space above the first row's three-line seed labels.
        figure.tight_layout(rect=(0, 0, 1, .96))
        figure.subplots_adjust(hspace=.35, top=.94)
        figure.savefig(out / 'figures/cases.pdf', dpi=130, bbox_inches='tight')
        plt.close(figure)
        for row in all_scores[all_scores.displayed_overlay].itertuples():
            (out / 'cases' / f'{row.image_id}_{row.arm}_seed{display_seed}.png').write_bytes(read(row.pred_path))
        result_figures(tables, out)
        for path in (manifest_path, feature_path, cut_path):
            inputs.append(dict(source='Yishan', path=path.relative_to(root).as_posix(),
                               bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest()))
        if aux_path.is_file():
            inputs.append(dict(source='Yishan_supplementary', path=aux_path.relative_to(root).as_posix(),
                               bytes=aux_path.stat().st_size, sha256=sha256(aux_path.read_bytes()).hexdigest()))
        pd.DataFrame(inputs).drop_duplicates(['source', 'path']).to_csv(out / 'input_inventory.csv', index=False)
        protocol = dict(results_source=source.describe(), selection_locked_sha256=source.sha256(source.results_path('selection_locked.json')),
                        final_seeds=lock['final_seeds'], selected_run_ids=sorted(run_map),
                        primary_features='immutable Yishan original E0 features; no Qingyu feature CSV',
                        primary_cutpoints='immutable original train-only tertiles', primary_holm_family_size=9,
                        primary_holm_family='3 original descriptors x E1-E0,E2-E0,E3-E0; separate family per aggregation unit',
                        supplementary='E0 ratios in separate supplementary files and correction family',
                        bootstrap_repetitions=repetitions, bootstrap_seed=BOOTSTRAP_SEED,
                        bootstrap='seed-average within image first; independent image resampling; equal-content-group mean sensitivity',
                        seed_interval='paired seed means; Student t n_seeds-1 df; no image resampling',
                        uncertainty_scope='conditional on selected configurations and trained models; does not include recipe/selection uncertainty',
                        case_rule='2 gains, 2 losses, 2 nearest zero; seed-average E3-E0; distinct content groups; image_id ties',
                        display_seed=display_seed, case_scores='case_all_seed_scores.csv; all seeds for E0–E3 also labeled in panels',
                        test_used_for_selection=False, model_inference_performed=False)
        (out / 'statistical_protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-results', type=Path, required=True)
    parser.add_argument('--results-subdir', default='results_v2')
    parser.add_argument('--output', type=Path, default=Path('results/analysis_v2/real_results_v2'))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(run(args.root, args.model_results, args.results_subdir, args.output))


if __name__ == '__main__':
    main()
