"""Model-independent, frozen-data descriptors and exploratory comparisons."""
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from src.analysis.features import FEATURES, compute_features
from src.data.preprocess import ARMS, preprocess

SPLITS = ("train", "val", "test")
CLASSES = ("benign", "malignant")


def strata(frame):
    for split in ("all", *SPLITS):
        part = frame if split == "all" else frame[frame.split == split]
        for label in ("all", *CLASSES):
            yield split, label, part if label == "all" else part[part.class_label == label]


def describe(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    result = {"n_total": len(values), "n_valid": len(finite), "n_missing": len(values) - len(finite)}
    for name, q in (("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1)):
        result[name] = float(np.quantile(finite, q)) if len(finite) else np.nan
    result["mean"] = float(finite.mean()) if len(finite) else np.nan
    result["std"] = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan
    return result


def numeric_summary(frame, columns):
    return pd.DataFrame([{"split": split, "class_label": label, "variable": column, **describe(part[column])}
                         for split, label, part in strata(frame) for column in columns])


def feature_shifts(frame):
    if frame.duplicated(["image_id", "arm"]).any():
        raise ValueError("Duplicate feature image/arm rows")
    if any(set(part.arm) != set(ARMS) for _, part in frame.groupby("image_id")):
        raise ValueError("Features must contain exactly E0–E3 for every image")
    base = frame[frame.arm == "E0"].set_index("image_id")
    result = frame[frame.arm != "E0"].copy().sort_values(["image_id", "arm"])
    for name in FEATURES:
        result[f"baseline_{name}"] = result.image_id.map(base[name])
        result[f"delta_{name}"] = result[name] - result[f"baseline_{name}"]
        denominator = result[f"baseline_{name}"].where(result[f"baseline_{name}"] != 0)
        result[f"relative_pct_{name}"] = 100 * result[f"delta_{name}"] / denominator
    result["baseline_validity_note"] = result.image_id.map(base.validity_note)
    return result.reset_index(drop=True)


def shift_summary(shifts):
    rows = []
    for split, label, part in strata(shifts):
        for arm in ARMS[1:]:
            selected = part[part.arm == arm]
            for name in FEATURES:
                values = selected[f"delta_{name}"]
                relative = selected[f"relative_pct_{name}"]
                finite = values[np.isfinite(values)]
                stats = describe(values)
                rows.append({"split": split, "class_label": label, "arm": arm, "feature": name,
                             **{f"delta_{k}": v for k, v in stats.items()},
                             "median_baseline": selected[f"baseline_{name}"].median(),
                             "median_processed": selected[name].median(),
                             "median_relative_pct": relative.median(),
                             "relative_n_valid": int(np.isfinite(relative).sum()),
                             "n_decreased": int((finite < 0).sum()), "n_unchanged": int((finite == 0).sum()),
                             "n_increased": int((finite > 0).sum()),
                             "fraction_decreased": float((finite < 0).mean()) if len(finite) else np.nan,
                             "fraction_increased": float((finite > 0).mean()) if len(finite) else np.nan})
    return pd.DataFrame(rows)


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    result = np.full(len(p), np.nan)
    indices = np.flatnonzero(np.isfinite(p))
    order = indices[np.argsort(p[indices], kind="stable")]
    if len(order):
        result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return result


def class_comparisons(frame):
    rows = []
    for split in ("all", *SPLITS):
        part = frame if split == "all" else frame[frame.split == split]
        for unit in ("image", "content_group_median"):
            data = part if unit == "image" else part.groupby(["group_id", "class_label"])[list(FEATURES)].median().reset_index()
            for name in FEATURES:
                a = data.loc[data.class_label == "benign", name].to_numpy(float)
                b = data.loc[data.class_label == "malignant", name].to_numpy(float)
                a, b = a[np.isfinite(a)], b[np.isfinite(b)]
                u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic") if len(a) and len(b) else (np.nan, np.nan)
                rows.append({"split": split, "unit": unit, "feature": name, "n_benign": len(a),
                             "n_malignant": len(b), "median_benign": np.median(a) if len(a) else np.nan,
                             "median_malignant": np.median(b) if len(b) else np.nan,
                             "u_benign": u, "p_two_sided": p,
                             "rank_biserial_benign_minus_malignant": 2*u/(len(a)*len(b))-1 if len(a)*len(b) else np.nan})
    result = pd.DataFrame(rows)
    result["p_holm_three_features"] = result.groupby(["split", "unit"])["p_two_sided"].transform(lambda x: holm(x))
    return result


def spearman_pairs(frame):
    rows = []
    for split, label, part in strata(frame):
        for unit in ("image", "content_group_median"):
            data = part if unit == "image" else part.groupby("group_id")[list(FEATURES)].median().reset_index()
            for a, b in combinations(FEATURES, 2):
                valid = data[[a, b]].replace([np.inf, -np.inf], np.nan).dropna()
                rho, p = spearmanr(valid[a], valid[b]) if len(valid) >= 3 and all(valid.nunique() > 1) else (np.nan, np.nan)
                rows.append({"split": split, "class_label": label, "unit": unit, "feature_a": a, "feature_b": b,
                             "n_pairs": len(valid), "spearman_rho": rho, "p_two_sided": p})
    result = pd.DataFrame(rows)
    result["p_holm_three_pairs"] = result.groupby(["split", "class_label", "unit"])["p_two_sided"].transform(lambda x: holm(x))
    return result


def select_representatives(original):
    train = original[(original.split == "train") & np.isfinite(original.contrast)].copy()
    if len(train) < 3:
        raise ValueError("Need at least three finite train contrast values")
    q33, q67 = np.quantile(train.contrast, [1/3, 2/3], method="linear")
    if q33 == q67:
        raise ValueError("Train contrast does not support three distinct strata")
    train["contrast_bin"] = np.where(train.contrast <= q33, "low", np.where(train.contrast <= q67, "medium", "high"))
    selected, used_groups = [], set()
    for name in ("low", "medium", "high"):
        pool = train[train.contrast_bin == name]
        target = pool.contrast.median()
        eligible = pool[~pool.group_id.isin(used_groups)].copy()
        if eligible.empty:
            raise ValueError("Cannot select distinct content groups in all three train strata")
        row = eligible.assign(distance=(eligible.contrast - target).abs()).sort_values(["distance", "image_id"]).iloc[0]
        used_groups.add(row.group_id)
        selected.append({**row.to_dict(), "target_stratum_median": target, "n_train_in_stratum": len(pool)})
    return pd.DataFrame(selected), {"q33": float(q33), "q67": float(q67), "n_train_valid": len(train),
                                    "quantile_method": "linear", "selection": "closest to within-bin median, image_id tie-break, distinct groups"}


def compute_tables(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "data/manifest.csv")
    records, descriptions = [], []
    group_sizes = manifest.groupby("group_id").size()
    for i, row in enumerate(manifest.to_dict("records"), 1):
        image = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape != mask.shape:
            raise ValueError(f"Invalid source pair: {row['image_id']}")
        descriptions.append({**row, "image_pixels": image.size, "aspect_width_over_height": image.shape[1]/image.shape[0],
                             "foreground_pixels": int((mask > 0).sum()), "foreground_fraction": float((mask > 0).mean()),
                             "content_group_size": int(group_sizes[row["group_id"]])})
        for arm in ARMS:
            records.append({**row, "arm": arm, **compute_features(preprocess(image, arm), mask)})
        if i % 100 == 0 or i == len(manifest):
            print(f"Feature extraction {i}/{len(manifest)}", flush=True)
    all_features = pd.DataFrame(records)
    original = all_features[all_features.arm == "E0"].drop(columns="arm").copy()
    tables = {"features_e0_e3": all_features, "original_features": original,
              "preprocess_feature_shift": feature_shifts(all_features), "data_description": pd.DataFrame(descriptions)}
    tables["preprocess_feature_shift_summary"] = shift_summary(tables["preprocess_feature_shift"])
    tables["original_feature_summary"] = numeric_summary(original, FEATURES)
    tables["data_description_summary"] = numeric_summary(tables["data_description"],
        ("orig_h", "orig_w", "image_pixels", "aspect_width_over_height", "foreground_fraction"))
    counts = manifest.groupby(["split", "class_label"]).agg(n_images=("image_id", "size"), n_groups=("group_id", "nunique")).reset_index()
    tables["split_class_counts"] = counts
    groups = manifest.groupby("group_id").agg(group_size=("image_id", "size"), split=("split", "first"), class_label=("class_label", "first")).reset_index()
    if (manifest.groupby("group_id").split.nunique() != 1).any() or (manifest.groupby("group_id").class_label.nunique() != 1).any():
        raise ValueError("Frozen group spans splits/classes")
    tables["duplicate_group_sizes"] = groups
    dist = []
    for split, label, part in strata(groups):
        for size, count in part.group_size.value_counts().sort_index().items():
            dist.append({"split": split, "class_label": label, "group_size": size, "n_groups": count, "n_images": size*count})
    tables["duplicate_group_size_distribution"] = pd.DataFrame(dist)
    audit = pd.read_csv(root / "data/audit_log.csv")
    decisions = pd.read_csv(root / "data/metadata/exclusion_decisions.csv")
    excluded = audit[audit.decision == "exclude_from_primary_keep_raw"].copy()
    if set(excluded.image_id) != set(decisions.image_id) or len(excluded) != 14:
        raise ValueError("Audit exclusions do not match 14 frozen exclusion decisions")
    inventory = pd.read_csv(root / "data/metadata/audit_inventory.csv")
    excluded = excluded.merge(decisions.drop(columns=["group_id"]), on="image_id", suffixes=("_audit", "_decision"), validate="one_to_one")
    excluded = excluded.merge(inventory[["image_id", "class_label"]], on="image_id", validate="one_to_one")
    tables["excluded_images"] = excluded
    tables["exclusion_reason_summary"] = excluded.groupby(["issue", "reason_audit", "reason_decision", "class_label"]).agg(
        n_images=("image_id", "size"), n_groups=("group_id", "nunique")).reset_index()
    tables["mann_whitney_features"] = class_comparisons(original)
    tables["spearman_feature_pairs"] = spearman_pairs(original)
    selected, bins = select_representatives(original)
    tables["representative_train_images"] = selected
    import json
    (output / "representative_selection_rule.json").write_text(json.dumps(bins, indent=2)+"\n")
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    return tables
