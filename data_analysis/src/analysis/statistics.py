"""Paired, group-aware statistics for real model results only."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ARMS = ("E0", "E1", "E2", "E3")
METRIC_COLUMNS = ("dice", "iou", "precision", "recall")


def validate_metrics(frame, manifest_rows, expected_seeds=(0, 1, 2)):
    required = {"image_id", "group_id", "class_label", "split", "arm", "seed", "run_id", "pred_path", *METRIC_COLUMNS}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing metric fields: {sorted(required - set(frame.columns))}")
    test_rows = {row["image_id"]: row for row in manifest_rows if row["split"] == "test"}
    data = frame.loc[frame["split"] == "test"].copy()
    if not test_rows or data.empty:
        raise ValueError("No formal test rows available")
    data["image_id"] = data["image_id"].astype(str)
    numeric_seed = pd.to_numeric(data["seed"], errors="raise")
    if numeric_seed.isna().any() or not np.all(numeric_seed == np.floor(numeric_seed)):
        raise ValueError("Seeds must be integer identifiers")
    data["seed"] = numeric_seed.astype(int)
    keys = ["image_id", "arm", "seed"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate image/arm/seed rows")
    expected = {(image_id, arm, seed) for image_id in test_rows for arm in ARMS for seed in expected_seeds}
    actual = set(data[keys].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"Incomplete or unexpected test pairs: missing={len(expected - actual)}, extra={len(actual - expected)}")
    for row in data[["image_id", "group_id", "class_label"]].drop_duplicates().itertuples(index=False):
        source = test_rows[row.image_id]
        if row.group_id != source["group_id"] or row.class_label != source["class_label"]:
            raise ValueError(f"Metadata disagrees with frozen manifest: {row.image_id}")
    for name in METRIC_COLUMNS:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all() or not data[name].between(0, 1).all():
            raise ValueError(f"{name} must be finite and within [0,1]")
    if data[["run_id", "pred_path"]].isna().any().any() or (data["pred_path"].astype(str).str.len() == 0).any():
        raise ValueError("Missing run or prediction path")
    return data.sort_values(keys).reset_index(drop=True)


def per_image_deltas(metrics):
    paired = metrics.pivot(index=["image_id", "seed"], columns="arm", values="dice")
    if not set(ARMS).issubset(paired.columns) or paired[list(ARMS)].isna().any().any():
        raise ValueError("Unmatched baseline/condition seed pairs")
    rows = []
    metadata = metrics[["image_id", "group_id", "class_label"]].drop_duplicates().set_index("image_id")
    for arm in ARMS[1:]:
        deltas = (paired[arm] - paired["E0"]).groupby(level="image_id").mean()
        for image_id, delta in deltas.items():
            rows.append({"image_id": image_id, "group_id": metadata.loc[image_id, "group_id"],
                         "class_label": metadata.loc[image_id, "class_label"], "arm": arm, "delta_dice": float(delta)})
    return pd.DataFrame(rows)


def cluster_bootstrap_ci(values, group_ids, n_bootstrap=2000, seed=20261203):
    values = np.asarray(values, dtype=float)
    groups = np.asarray(group_ids, dtype=str)
    if len(values) != len(groups) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires matched, finite image effects")
    unique = np.unique(groups)
    if len(unique) < 2:
        return float("nan"), float("nan"), len(unique)
    group_sums = np.array([values[groups == group].sum() for group in unique])
    group_counts = np.array([(groups == group).sum() for group in unique])
    sampled = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n_bootstrap)
    estimates = (sampled @ group_sums) / (sampled @ group_counts)
    low, high = np.quantile(estimates, [.025, .975])
    return float(low), float(high), len(unique)


def analyze_results(metrics, feature_frame, cutpoints, n_bootstrap=2000):
    main = []
    for arm, subset in metrics.groupby("arm"):
        for name in METRIC_COLUMNS:
            per_seed = subset.groupby("seed")[name].mean()
            main.append({"arm": arm, "metric": name, "mean": float(per_seed.mean()),
                         "sd_across_seeds": float(per_seed.std(ddof=1)), "n_seeds": len(per_seed),
                         "n_images": subset.image_id.nunique()})
    deltas = per_image_deltas(metrics)
    effects = []
    for arm, subset in deltas.groupby("arm"):
        for label in ["all", "benign", "malignant"]:
            part = subset if label == "all" else subset[subset.class_label == label]
            low, high, ng = cluster_bootstrap_ci(part.delta_dice, part.group_id, n_bootstrap=n_bootstrap)
            effects.append({"arm": arm, "class_label": label, "mean_delta_dice": part.delta_dice.mean(),
                            "ci95_low": low, "ci95_high": high, "n_images": len(part), "n_groups": ng})
    merged = deltas.merge(feature_frame, on="image_id", how="left", validate="many_to_one")
    correlations, feature_ranges = [], []
    for arm, subset in merged.groupby("arm"):
        for feature in ("contrast", "speckle_proxy", "boundary_sharpness"):
            valid = subset[np.isfinite(subset[feature])].copy()
            if len(valid) >= 3 and valid[feature].nunique() > 1 and valid.delta_dice.nunique() > 1:
                rho, p = spearmanr(valid[feature], valid.delta_dice)
            else:
                rho, p = float("nan"), float("nan")
            correlations.append({"arm": arm, "feature": feature, "spearman_rho": rho,
                                 "exploratory_p_value": p, "n_images": len(valid)})
            q = cutpoints[feature]
            if q["q33"] is None or q["q33"] == q["q67"]:
                continue
            for label, selection in [("low", valid[feature] <= q["q33"]),
                                     ("medium", (valid[feature] > q["q33"]) & (valid[feature] <= q["q67"])),
                                     ("high", valid[feature] > q["q67"])]:
                part = valid[selection]
                low, high, ng = cluster_bootstrap_ci(part.delta_dice, part.group_id, n_bootstrap=n_bootstrap)
                feature_ranges.append({"arm": arm, "feature": feature, "range": label,
                                       "mean_delta_dice": part.delta_dice.mean(), "ci95_low": low,
                                       "ci95_high": high, "n_images": len(part), "n_groups": ng})
    return {"main_metrics": pd.DataFrame(main), "per_image_deltas": deltas,
            "paired_effects": pd.DataFrame(effects), "feature_correlations": pd.DataFrame(correlations),
            "feature_ranges": pd.DataFrame(feature_ranges)}
