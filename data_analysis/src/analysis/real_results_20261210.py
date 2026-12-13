"""Route A: read-only model delivery, paired image effects, and auditable summaries."""
import argparse
from pathlib import Path
from hashlib import sha256
import io
import json

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.analysis.features import FEATURES
from src.analysis.dataset_v2 import holm
from src.analysis.statistics import METRIC_COLUMNS, validate_metrics, per_image_deltas
from src.analysis.selected_e3_k5 import validate_selected_configs
from src.analysis.model_source import ModelResults

BOOTSTRAP_SEED = 20261203
BOOTSTRAP_REPETITIONS = 5000
RATIOS = ('background_cv', 'edge_to_texture_ratio')
DESCRIPTORS = (*FEATURES, *RATIOS)
COMPARISONS = (('E1', 'E0'), ('E2', 'E0'), ('E3', 'E0'), ('E3', 'E1'), ('E3', 'E2'))


def bootstrap(values, groups, repetitions=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED):
    """Uniform group resampling, image-weighted mean, conditional on trained models.

    Sorted groups and integer draws reproduce the accepted teammate implementation.
    Seeds are averaged within image before calling this function.
    """
    values, groups = np.asarray(values, float), np.asarray(groups, str)
    if len(values) != len(groups) or not np.isfinite(values).all() or repetitions < 1:
        raise ValueError('Expected matched finite image effects and positive repetitions')
    unique = np.unique(groups)
    if not len(values):
        return dict(mean_delta=np.nan, ci95_low=np.nan, ci95_high=np.nan, n_images=0, n_groups=0)
    sums = np.array([values[groups == g].sum() for g in unique])
    counts = np.array([(groups == g).sum() for g in unique])
    draws = np.random.default_rng(seed).integers(len(unique), size=(repetitions, len(unique)))
    estimates = sums[draws].sum(1) / counts[draws].sum(1)
    low, high = np.quantile(estimates, [.025, .975]) if len(unique) > 1 else (np.nan, np.nan)
    return dict(mean_delta=float(values.mean()), ci95_low=float(low), ci95_high=float(high),
                n_images=len(values), n_groups=len(unique))


def paired_deltas(metrics, comparisons=COMPARISONS):
    rows = []
    metadata = metrics[['image_id', 'group_id', 'class_label']].drop_duplicates()
    if metadata.image_id.duplicated().any() or metrics.duplicated(['image_id', 'arm', 'seed']).any():
        raise ValueError('Ambiguous metadata or duplicate pairs')
    for metric in ('dice', 'iou'):
        pivot = metrics.pivot(index=['image_id', 'seed'], columns='arm', values=metric)
        for treatment, comparator in comparisons:
            if treatment not in pivot or comparator not in pivot or pivot[[treatment, comparator]].isna().any().any():
                raise ValueError('Unmatched image/seed pairs')
            paired = (pivot[treatment] - pivot[comparator]).groupby('image_id').mean().rename('delta').reset_index()
            paired = paired.merge(metadata, on='image_id', validate='one_to_one')
            paired['comparison'], paired['metric'] = f'{treatment}-{comparator}', metric
            paired['analysis_role'] = 'primary' if comparator == 'E0' and metric == 'dice' else 'secondary_exploratory'
            rows.append(paired)
    return pd.concat(rows, ignore_index=True)


def main_tables(metrics):
    seeds, means = [], []
    for label in ('all', 'benign', 'malignant'):
        data = metrics if label == 'all' else metrics[metrics.class_label == label]
        for arm, part in data.groupby('arm', sort=True):
            frame = part.groupby('seed')[list(METRIC_COLUMNS)].mean()
            for seed, values in frame.iterrows():
                seeds.append(dict(class_label=label, arm=arm, seed=int(seed), n_images=part.image_id.nunique(), **values.to_dict()))
            for metric in METRIC_COLUMNS:
                means.append(dict(class_label=label, arm=arm, metric=metric, mean=frame[metric].mean(),
                                  seed_sd=frame[metric].std(ddof=1), n_seeds=len(frame), n_images=part.image_id.nunique(),
                                  n_groups=part.group_id.nunique(),
                                  **{f'seed_{s}': frame.loc[s, metric] for s in frame.index}))
    return pd.DataFrame(seeds), pd.DataFrame(means)


def effect_table(deltas):
    records = []
    for (metric, comparison, role), part in deltas.groupby(['metric', 'comparison', 'analysis_role'], sort=True):
        for label in ('all', 'benign', 'malignant'):
            p = part if label == 'all' else part[part.class_label == label]
            records.append(dict(metric=metric, comparison=comparison, analysis_role=role, class_label=label,
                                **bootstrap(p.delta, p.group_id), n_positive=int((p.delta > 0).sum()),
                                n_negative=int((p.delta < 0).sum()), n_zero=int((p.delta == 0).sum()),
                                repetitions=BOOTSTRAP_REPETITIONS, rng_seed=BOOTSTRAP_SEED))
    return pd.DataFrame(records)


def build_cutpoints(features, frozen):
    rows = []
    for feature in DESCRIPTORS:
        if feature in FEATURES:
            row = dict(frozen[feature]); source = 'original frozen results/analysis/feature_bins_train.json'
        else:
            values = features.loc[features.split == 'train', feature].to_numpy(float)
            values = values[np.isfinite(values)]
            lo, hi = np.quantile(values, [1/3, 2/3])
            row = dict(q33=float(lo), q67=float(hi), n_train_valid=len(values))
            source = 'supplementary E0 only; train-only linear tertiles; exploratory'
        rows.append(dict(feature=feature, **row, source=source))
    return pd.DataFrame(rows)


def correlations(data, feature_names, family):
    rows = []
    for comparison, part in data.groupby('comparison', sort=True):
        for feature in feature_names:
            for unit in ('image', 'content_group_mean'):
                f = part[['group_id', 'delta', feature]].replace([np.inf, -np.inf], np.nan).dropna()
                if unit == 'content_group_mean':
                    f = f.groupby('group_id')[['delta', feature]].mean().reset_index()
                rho, p = spearmanr(f[feature], f.delta) if len(f) >= 3 and f[feature].nunique() > 1 and f.delta.nunique() > 1 else (np.nan, np.nan)
                rows.append(dict(comparison=comparison, feature=feature, unit=unit, n=len(f),
                                 spearman_rho=float(rho), exploratory_p=float(p), family=family,
                                 interpretation='exploratory association; not causal; GT-conditioned'))
    result = pd.DataFrame(rows)
    result['p_holm_within_family_unit'] = result.groupby(['family', 'unit']).exploratory_p.transform(lambda x: holm(x))
    return result


def select_rule_cases(deltas, n_each=2):
    """Two gains, two losses, two closest-to-zero; ID ties, no reused content group."""
    selected, used = [], set()
    orderings = [
        ('improved', deltas[deltas.delta > 0].sort_values(['delta', 'image_id'], ascending=[False, True])),
        ('worsened', deltas[deltas.delta < 0].sort_values(['delta', 'image_id'])),
        ('near_zero', deltas.assign(abs_delta=deltas.delta.abs()).sort_values(['abs_delta', 'image_id'])),
    ]
    for name, ordered in orderings:
        picked = 0
        for _, row in ordered.iterrows():
            if row.group_id in used:
                continue
            selected.append({**row.to_dict(), 'case_type': name, 'within_rule_rank': picked + 1, 'display_seed': 0})
            used.add(row.group_id); picked += 1
            if picked == n_each:
                break
        if picked != n_each:
            raise ValueError('Not enough distinct groups for the fixed case rule')
    return pd.DataFrame(selected)


def run(root, model_results):
    """Recompute every real-result table from the model project's delivered files.

    model_results: the model project root (folder containing results/eval/) or its ZIP.
    """
    root = Path(root).resolve(); base = root / 'results/analysis_v2'
    out = base / 'real_results_20261210'
    for name in ('inputs', 'cases', 'figures', 'verification', 'reports', 'references'):
        (out / name).mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / 'data/manifest.csv')
    write = lambda name, frame: frame.to_csv(out / f'{name}.csv', index=False)
    inputs = []
    with ModelResults(model_results) as source:
        source_info = source.describe()
        def read(rel):
            data = source.read(rel)
            inputs.append(dict(archive_path=rel, bytes=len(data), sha256=sha256(data).hexdigest()))
            return data
        frame = lambda name: pd.read_csv(io.BytesIO(read(name)))
        raw = read('results/eval/per_image_metrics.csv')
        (out / 'inputs/per_image_metrics.csv').write_bytes(raw)
        metrics = pd.read_csv(io.BytesIO(raw)); test = validate_metrics(metrics, manifest.to_dict('records'))
        selection = json.loads(read('results/selection.json'))
        validate_selected_configs(selection['selected'])
        run_map = {r['run_id']: r for r in selection['selected']}
        configs = []
        for r in selection['selected']:
            c = r['config']
            if c['manifest'] != sha256((root / 'data/manifest.csv').read_bytes()).hexdigest():
                raise ValueError('Run used another manifest')
            if (c['kernel'], c['clip']) != (5 if c['arm'] == 'E3' else 3, 2.):
                raise ValueError('Unexpected selected setting')
            configs.append(dict(run_id=r['run_id'], arm=c['arm'], seed=c['seed'], kernel=c['kernel'], clip=c['clip'],
                                grid='8x8', max_epochs=c['epochs'], best_epoch=r['best_epoch'], best_val=r['best_val'],
                                lr=c['lr'], batch=c['batch'], patience=c['patience'],
                                checkpoint_sha256=r['checkpoint_sha256']))
        config = pd.DataFrame(configs); write('selected_configurations', config)
        annotated = metrics.merge(config[['run_id', 'arm', 'seed', 'kernel', 'clip']], on=['run_id', 'arm', 'seed'],
                                  how='left', validate='many_to_one')
        if annotated.kernel.isna().any(): raise ValueError('Metric run not selected')
        write('per_image_metrics_with_config', annotated)
        write('test_metrics_with_config', annotated[annotated.split == 'test'])
        checks = []; masks = {}; truth = manifest.set_index('image_id')
        for r in metrics.itertuples(index=False):
            m = truth.loc[r.image_id]
            if any(getattr(r, k) != m[k] for k in ('split', 'group_id', 'class_label')): raise ValueError('Metric metadata mismatch')
            if r.image_id not in masks: masks[r.image_id] = cv2.imread(str(root / m.mask_path), cv2.IMREAD_GRAYSCALE) > 0
            gt = masks[r.image_id]; pred = cv2.imdecode(np.frombuffer(read(r.pred_path), np.uint8), cv2.IMREAD_UNCHANGED)
            if pred is None or pred.dtype != np.uint8 or pred.shape != gt.shape or not np.isin(pred, [0, 255]).all(): raise ValueError('Invalid prediction')
            p = pred > 0; tp = int((p & gt).sum()); fp = int((p & ~gt).sum()); fn = int((~p & gt).sum())
            scores = [2*tp/max(1, 2*tp+fp+fn), tp/max(1, tp+fp+fn), tp/max(1, tp+fp), tp/max(1, tp+fn)]
            error = max(abs(getattr(r, k)-v) for k, v in zip(METRIC_COLUMNS, scores))
            if error > 1e-12: raise ValueError('Prediction metric mismatch')
            checks.append(dict(image_id=r.image_id, arm=r.arm, seed=r.seed, split=r.split, max_abs_metric_error=error))
        write('prediction_metric_checks', pd.DataFrame(checks))
        seeds, main = main_tables(test); write('main_by_seed', seeds); write('main_summary', main)
        deltas = paired_deltas(test); write('per_image_paired_deltas', deltas)
        effects = effect_table(deltas); write('paired_effects', effects)
        # Independent cross-check with the unchanged original Yishan helper.
        legacy = per_image_deltas(test).rename(columns={'arm': 'treatment', 'delta_dice': 'legacy_delta'})
        p = deltas[(deltas.metric == 'dice') & (deltas.analysis_role == 'primary')].copy()
        p['treatment'] = p.comparison.str[:2]
        check = p.merge(legacy[['image_id', 'treatment', 'legacy_delta']], on=['image_id', 'treatment'], validate='one_to_one')
        np.testing.assert_allclose(check.delta, check.legacy_delta, atol=1e-15)
        features = pd.read_csv(base / 'original_features.csv')
        aux = pd.read_csv(base / 'supplementary_scale_invariant/per_image_metrics.csv')
        features = features.merge(aux[aux.arm == 'E0'][['image_id', *RATIOS]], on='image_id', validate='one_to_one')
        write('original_features_yishan', features)
        frozen_bytes = (root / 'results/analysis/feature_bins_train.json').read_bytes()
        (out / 'inputs/original_feature_bins_train.json').write_bytes(frozen_bytes)
        cuts = build_cutpoints(features, json.loads(frozen_bytes)); write('train_cutpoints', cuts)
        assoc = p.merge(features[['image_id', *DESCRIPTORS]], on='image_id', validate='many_to_one')
        write('feature_delta_inputs', assoc)
        correlations_all = pd.concat([correlations(assoc, FEATURES, 'original_primary_features_9_tests'),
                                      correlations(assoc, RATIOS, 'supplementary_6_tests')], ignore_index=True)
        write('feature_correlations', correlations_all)
        ranges = []
        for comparison, part in assoc.groupby('comparison', sort=True):
            for c in cuts.itertuples():
                valid = part[np.isfinite(part[c.feature])]
                bins = np.where(valid[c.feature] <= c.q33, 'low', np.where(valid[c.feature] <= c.q67, 'medium', 'high'))
                for level in ('low', 'medium', 'high'):
                    f = valid[bins == level]
                    ranges.append(dict(comparison=comparison, feature=c.feature, level=level, q33=c.q33, q67=c.q67,
                                       feature_role='primary' if c.feature in FEATURES else 'supplementary',
                                       **bootstrap(f.delta, f.group_id), exploratory=True))
        write('feature_stratified_effects', pd.DataFrame(ranges))
        kernel = pd.read_csv(base / 'selected_e3_k5_20261210/e3_k3_vs_k5_changes.csv')
        kernel_names = [f'relative_pct_{name}' for name in DESCRIPTORS]
        e3 = p[p.comparison == 'E3-E0'].merge(kernel[['image_id', *kernel_names]], on='image_id', validate='one_to_one')
        write('kernel_change_delta_inputs', e3)
        write('kernel_change_correlations', correlations(e3, kernel_names, 'kernel_change_5_tests'))
        cases = select_rule_cases(p[p.comparison == 'E3-E0'], n_each=2)
        for arm in ('E0', 'E3'):
            a = test[(test.arm == arm) & (test.seed == 0)].set_index('image_id')
            cases[f'seed0_dice_{arm}'] = cases.image_id.map(a.dice)
            cases[f'archive_pred_path_{arm}'] = cases.image_id.map(a.pred_path)
            local_paths = []
            for r in cases.itertuples():
                rel = f'cases/{r.image_id}_{arm}_seed0.png'
                (out / rel).write_bytes(read(a.loc[r.image_id, 'pred_path']))
                local_paths.append(out.relative_to(root).as_posix() + '/' + rel)
            cases[f'local_pred_path_{arm}'] = local_paths
        write('selected_cases', cases)
        reported_ids = [('largest_gain', 'benign_41'), ('middle_rank', 'malignant_70'), ('largest_loss', 'benign_374')]
        case_audit = []
        e3p = p[p.comparison == 'E3-E0'].set_index('image_id')
        for label, ident in reported_ids:
            rows = test[test.image_id == ident].pivot(index='seed', columns='arm', values='dice')
            single = rows.E3-rows.E0; mean = float(single.mean())
            closest = int((single-mean).abs().sort_index().idxmin())
            case_audit.append(dict(teammate_rule=label, image_id=ident, mean_delta=mean,
                                   mean_delta_matches=e3p.loc[ident, 'delta'] == mean,
                                   teammate_display_seed=closest, current_display_seed=0,
                                   current_selection=';'.join(cases.loc[cases.image_id == ident, 'case_type']),
                                   seed0_dice_E0=rows.loc[0, 'E0'], seed0_dice_E3=rows.loc[0, 'E3'],
                                   teammate_seed_dice_E0=rows.loc[closest, 'E0'], teammate_seed_dice_E3=rows.loc[closest, 'E3']))
        write('teammate_cases_reconciliation', pd.DataFrame(case_audit))
        unique_runs = {r['run_id']: r for r in [*selection['candidates'], *selection['selected']]}
        histories, learning = [], []
        for ident, r in unique_runs.items():
            h = frame(f'results/runs/{ident}/history.csv'); c = r['config']; selected = ident in run_map
            histories.append(h.assign(run_id=ident, arm=c['arm'], seed=c['seed'], kernel=c['kernel'], clip=c['clip'], selected=selected))
            seed_mean = test[(test.run_id == ident)].dice.mean()
            learning.append(dict(run_id=ident, arm=c['arm'], seed=c['seed'], kernel=c['kernel'], clip=c['clip'],
                                 selected=selected, best_epoch=r['best_epoch'], best_val_dice=r['best_val'],
                                 epochs_executed=len(h), epoch_cap=c['epochs'], best_at_cap=r['best_epoch'] == c['epochs'],
                                 ran_to_cap=int(h.epoch.max()) == c['epochs'], zero_val_epochs=int(h.val_dice.eq(0).sum()),
                                 zero_epoch_ids=';'.join(h.loc[h.val_dice.eq(0), 'epoch'].astype(str)),
                                 test_dice=seed_mean, training_seconds=h.seconds.sum()))
        learning = pd.DataFrame(learning); write('learning_runs', learning); write('learning_history', pd.concat(histories, ignore_index=True))
        selected = learning[learning.selected]
        write('learning_arm_summary', selected.groupby('arm').agg(n_runs=('seed','size'), min_best_epoch=('best_epoch','min'),
              max_best_epoch=('best_epoch','max'), best_at_cap=('best_at_cap','sum'), ran_to_cap=('ran_to_cap','sum'),
              runs_with_zero_val=('zero_val_epochs',lambda x: int((x>0).sum())), zero_val_epochs=('zero_val_epochs','sum')).reset_index())
        write('learning_seed_summary', selected.groupby('seed').agg(mean_test_dice=('test_dice','mean'),
              mean_best_val_dice=('best_val_dice','mean'), zero_val_epochs=('zero_val_epochs','sum'), n_runs=('run_id','size')).reset_index())
        # Numerical reconciliation uses archive CSV values; PDF prints these at 3 decimals.
        comparisons = []
        def reconcile(category, key, y, q, reason='Same metric definition and aggregation; PDF is rounded to 3 decimals'):
            equal = bool(np.isclose(y, q, rtol=0, atol=1e-12))
            comparisons.append(dict(category=category, key=key, yishan_value=y, teammate_value=q,
                                     absolute_difference=abs(y-q), status='consistent' if equal else 'different', reason=reason))
        delivered = pd.read_csv(io.BytesIO(read('results/analysis/summary.csv')), header=[0,1], index_col=0).dropna(how='all')
        for r in main[main.class_label == 'all'].itertuples():
            reconcile('main_mean', f'{r.arm}/{r.metric}', r.mean, float(delivered.loc[r.arm, (r.metric, 'mean')]))
            reconcile('main_seed_sd', f'{r.arm}/{r.metric}', r.seed_sd, float(delivered.loc[r.arm, (r.metric, 'std')]))
        incoming_seed = frame('results/analysis/by_seed.csv').set_index(['arm','seed'])
        for r in seeds[seeds.class_label == 'all'].itertuples():
            for metric in METRIC_COLUMNS: reconcile('seed_mean', f'{r.arm}/{r.seed}/{metric}', getattr(r,metric), incoming_seed.loc[(r.arm,r.seed),metric])
        incoming_class = frame('results/analysis/by_class.csv').set_index(['class_label','arm'])
        for r in main[main.class_label != 'all'].itertuples(): reconcile('class_mean', f'{r.class_label}/{r.arm}/{r.metric}', r.mean, incoming_class.loc[(r.class_label,r.arm),r.metric])
        inc_effects = frame('results/analysis/paired_intervals.csv').set_index(['comparison','subset'])
        for r in effects[effects.metric == 'dice'].itertuples():
            q = inc_effects.loc[(r.comparison, r.class_label)]
            for col, field in [('mean_delta','mean'),('ci95_low','lower'),('ci95_high','upper'),('n_images','images'),('n_groups','groups')]:
                reconcile('paired_dice', f'{r.comparison}/{r.class_label}/{col}', getattr(r,col), q[field],
                          'Same seed-averaged pairs, sorted groups, uniform integer draws, 5000 replicates, RNG seed 20261203')
        incoming_rho = frame('results/analysis/spearman.csv').set_index(['comparison','feature'])
        for r in correlations_all[(correlations_all.unit == 'image') & correlations_all.feature.isin(FEATURES)].itertuples():
            reconcile('feature_rho', f'{r.comparison}/{r.feature}', r.spearman_rho, incoming_rho.loc[(r.comparison,r.feature),'rho'],
                      'Intentional definition difference: Yishan frozen features/ring/patches versus teammate alternative; not a metric or model mismatch')
        write('report_reconciliation', pd.DataFrame(comparisons))
        # Preserve the exact reported data used for reconciliation, without executing archive code.
        for name in ('summary.csv','by_seed.csv','by_class.csv','paired_intervals.csv','spearman.csv','feature_bins.csv','train_cutpoints.json'):
            (out/'inputs'/('teammate_'+name)).write_bytes(read('results/analysis/'+name))
    write('input_inventory', pd.DataFrame(inputs).drop_duplicates('archive_path'))
    (out/'statistical_protocol.json').write_text(json.dumps(dict(
        route='A: validation-selected pipelines', bootstrap_repetitions=BOOTSTRAP_REPETITIONS, bootstrap_rng_seed=BOOTSTRAP_SEED,
        bootstrap_algorithm='sorted content groups; uniform integer draws with replacement; retain within-group image multiplicity; image-weighted mean',
        paired_unit='matched image and seed; average seed differences within image first', ci_scope='conditional on the 12 trained selected models; no new-training or selection uncertainty',
        case_rule='2 largest positive; 2 most negative; 2 closest to zero after exclusions; distinct groups; image_id tie-break; fixed display seed 0',
        secondary_contrasts='E3-E1 and E3-E2 exploratory selected-pipeline contrasts, not single-operation causal ablations',
        test_used_for_parameter_selection=False, no_retraining=True, prior_results_unchanged=True,
        feature_source='Yishan original_features.csv + E0 supplementary; never teammate features.csv',
        model_results_source=source_info), indent=2)+'\n')
    print(f'Completed Route A tables: {len(test)} test rows, {len(effects)} paired summaries, {len(cases)} rule cases', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description='Recompute the real-result tables from the model project outputs.')
    parser.add_argument('--model-results', type=Path, required=True,
                        help='Model project root (contains results/eval/per_image_metrics.csv) or a ZIP of it')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='This analysis project root')
    args = parser.parse_args()
    run(args.root, args.model_results)


if __name__ == '__main__':
    main()
