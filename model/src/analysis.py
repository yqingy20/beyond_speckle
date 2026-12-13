"""Paired held-out analysis of matched runs. Run from the project root."""
import argparse
import json
import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FEATURES = ["contrast", "speckle_proxy", "boundary_sharpness"]
METRICS = ["dice", "iou", "precision", "recall"]


def describe_image(image, mask):
    """GT-conditioned descriptors in native pixel units; no preprocessing or predictions."""
    fg = mask > 0
    intensity = image.astype(np.float32)
    distance = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (distance > 0) & (distance <= 12) & (image > 8)
    lesion, tissue = intensity[fg], intensity[ring]
    issues = []
    contrast = np.nan
    if len(tissue) >= 16 and len(lesion) >= 16:
        pooled = np.sqrt((lesion.var() + tissue.var())/2)
        if pooled > 1e-6:
            contrast = abs(lesion.mean()-tissue.mean()) / pooled
    if not np.isfinite(contrast):
        issues.append("insufficient ring or zero variance")

    # Require lesion-free support and >=90% non-dark pixels to limit black-frame bias.
    h, w = image.shape
    variations = []
    for y in range(h//10, 9*h//10-15, 16):
        for x in range(w//10, 9*w//10-15, 16):
            region = np.s_[y:y+16, x:x+16]
            patch = intensity[region]
            if not fg[region].any() and (patch > 8).mean() >= .9:
                variations.append(patch.std())
    speckle = np.median(variations) if variations else np.nan
    if not variations:
        issues.append("no eligible patches")

    gx = cv2.Sobel(intensity, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(intensity, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    interior = cv2.erode(fg.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
    rim = fg & ~interior
    sharp = np.hypot(gx, gy)[rim].mean() if rim.any() else np.nan
    if not rim.any():
        issues.append("empty inner boundary")
    return dict(contrast=contrast, speckle_proxy=speckle, boundary_sharpness=sharp,
                validity_note="; ".join(issues) or "ok")


def features(manifest, directory):
    rows = []
    for row in manifest.itertuples():
        image = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(row.mask_path, cv2.IMREAD_GRAYSCALE)
        rows.append(dict(image_id=row.image_id, **describe_image(image, mask)))
    f = pd.DataFrame(rows)
    f.to_csv(directory/"features.csv", index=False)
    return f


def paired_interval(df, repetitions=5000):
    """Resample content groups uniformly, then compute the image-weighted mean."""
    sums = df.groupby("group_id").delta.agg(["sum","size"]).to_numpy()
    rng = np.random.default_rng(20261203)
    draws = rng.integers(len(sums), size=(repetitions,len(sums)))
    rep = sums[:,0][draws].sum(1)/sums[:,1][draws].sum(1)
    lo, hi = np.quantile(rep,[.025,.975])
    return dict(mean=df.delta.mean(), lower=lo, upper=hi, images=len(df), groups=len(sums))


def checked_metrics(manifest, root):
    data = pd.read_csv(root/"eval/per_image_metrics.csv")
    locked = json.loads((root/"selection.json").read_text())["selected"]
    arms = sorted(set(r["config"]["arm"] for r in locked))
    keys = ["image_id","arm","seed"]
    test = data.loc[data.split=="test"].copy()
    cases = manifest[manifest.split=="test"]
    expected = set(itertools.product(cases.image_id, arms, (0,1,2)))
    if set(test[keys].itertuples(index=False,name=None)) != expected or test.duplicated(keys).any():
        raise ValueError("Incomplete or duplicate held-out pairings")
    if not np.isfinite(test[METRICS]).all().all() or not ((test[METRICS]>=0)&(test[METRICS]<=1)).all().all():
        raise ValueError("Nonfinite or out-of-range metric")
    truth = cases.set_index("image_id")
    for col in ("group_id","class_label"):
        if not (test[col] == test.image_id.map(truth[col])).all():
            raise ValueError(f"Manifest mismatch: {col}")
    return test, arms


def analyze(root):
    directory = root/"analysis"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv("data/manifest.csv")
    f = features(manifest, directory)
    test, arms = checked_metrics(manifest,root)
    bins = {}
    train = f[f.image_id.isin(manifest[manifest.split=="train"].image_id)]
    for name in FEATURES:
        lo, hi = train[name].quantile([1/3,2/3])
        bins[name] = [lo,hi]
        f[name+"_bin"] = pd.cut(f[name],[-np.inf,lo,hi,np.inf],labels=["low","medium","high"])
    (directory/"train_cutpoints.json").write_text(json.dumps(bins,indent=2))
    by_seed = test.groupby(["arm","seed"])[METRICS].mean().reset_index()
    by_seed.to_csv(directory/"by_seed.csv",index=False)
    by_seed.groupby("arm")[METRICS].agg(["mean","std"]).to_csv(directory/"summary.csv")
    test.groupby(["class_label","arm"])[METRICS].mean().to_csv(directory/"by_class.csv")
    pivot = test.pivot(index=["image_id","group_id","class_label","seed"],columns="arm",values="dice")
    pairs = [(arm,"E0") for arm in arms if arm!="E0"] + [("E3","E1"),("E3","E2")]
    estimates, case_deltas, relationships, strata = [], [], [], []
    for treatment, comparator in pairs:
        matched = (pivot[treatment]-pivot[comparator]).rename("delta").reset_index()
        means = matched.groupby(["image_id","group_id","class_label"]).delta.mean().reset_index()
        means = means.merge(f,on="image_id",validate="one_to_one")
        label = treatment+"-"+comparator
        means["comparison"] = label
        case_deltas.append(means)
        for group, frame in [("all",means),*means.groupby("class_label")]:
            estimates.append(dict(comparison=label,subset=group,**paired_interval(frame)))
        if comparator!="E0":
            continue
        for name in FEATURES:
            valid = means.dropna(subset=[name,"delta"])
            rho = spearmanr(valid[name],valid.delta).statistic if len(valid)>2 and valid[name].nunique()>1 and valid.delta.nunique()>1 else np.nan
            relationships.append(dict(comparison=label,feature=name,n=len(valid),rho=rho))
            for level, frame in valid.groupby(name+"_bin",observed=True):
                strata.append(dict(comparison=label,feature=name,level=level,**paired_interval(frame)))
    pd.concat(case_deltas).to_csv(directory/"paired_images.csv",index=False)
    pd.DataFrame(estimates).to_csv(directory/"paired_intervals.csv",index=False)
    pd.DataFrame(relationships).to_csv(directory/"spearman.csv",index=False)
    pd.DataFrame(strata).to_csv(directory/"feature_bins.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    analyze(parser.parse_args().output)
