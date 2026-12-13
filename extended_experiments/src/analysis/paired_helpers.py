"""Shared paired-statistics helpers; unchanged numerical definitions."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.analysis.features import FEATURES
from src.analysis.statistics import METRIC_COLUMNS
from src.analysis.multiple_testing import holm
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
