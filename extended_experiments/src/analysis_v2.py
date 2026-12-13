"""Post-lock v2 analysis of saved metrics; no training or prediction is performed.

Run from Qingyu: python -m src.analysis_v2 --output results_v2
Primary inference uses locked selected run IDs. Every resampling unit, scale,
configuration and seed is retained in the accompanying CSVs and method JSON.
"""
import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.input_features_v2 import compute_descriptors

METRICS = ("dice", "iou", "precision", "recall")
ARMS = ("E0", "E1", "E2", "E3")
BOOTSTRAP_REPETITIONS = 5000
BOOTSTRAP_SEED = 20261203


@dataclass
class Context:
    root: Path
    output: Path
    manifest: pd.DataFrame
    locked: dict
    selection: dict
    seeds: tuple
    primary: pd.DataFrame
    evaluated: pd.DataFrame
    lock_sha256: str


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config_key(config):
    return config["arm"], int(config["kernel"]), float(config["clip"])


def _records(records):
    result = {}
    for record in records:
        if record["run_id"] in result:
            raise ValueError("duplicate run record")
        result[record["run_id"]] = record
    return result


def load_context(output, root=None):
    """Validate exact image×run coverage and lock provenance before statistics."""
    output = Path(output).resolve()
    root = Path(root).resolve() if root else output.parent
    locked = json.loads((output / "selection_locked.json").read_text())
    if locked.get("protocol_version") != 2:
        raise ValueError("V2 analysis requires protocol_version 2")
    digest = _sha(output / "selection_locked.json")
    external = (output / "selection_locked.sha256").read_text().split()[0]
    selection = json.loads((output / "selection.json").read_text())
    if digest != external or digest != selection.get("selection_locked_sha256"):
        raise ValueError("Selection lock hash mismatch")
    seeds = tuple(int(s) for s in locked["final_seeds"])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid final seed set")
    selected = _records(selection["selected"])
    evaluated = _records(selection.get("evaluated", []))
    if not selected or not set(selected) <= set(evaluated):
        raise ValueError("Selected runs have not all been evaluated")
    configs = {_config_key(c) for c in locked["selected_configs"]}
    if {c[0] for c in configs} != set(ARMS) or len(configs) != len(ARMS):
        raise ValueError("Expected one locked selected configuration per E0–E3 arm")
    expected_selected = set(itertools.product(configs, seeds))
    selected_keys = [(_config_key(r["config"]), int(r["config"]["seed"])) for r in selected.values()]
    if len(set(selected_keys)) != len(selected_keys) or set(selected_keys) != expected_selected:
        raise ValueError("Incomplete or duplicate selected configuration/seed records")
    for run_id, record in selected.items():
        other = evaluated[run_id]
        if record["config"] != other["config"] or record.get("checkpoint_sha256") != other.get("checkpoint_sha256"):
            raise ValueError("Selected/evaluated run provenance mismatch")
    manifest = pd.read_csv(root / "data/manifest.csv")
    if manifest.image_id.duplicated().any():
        raise ValueError("duplicate manifest image ID")
    cases = manifest[manifest.split == "test"].set_index("image_id")
    if not len(cases):
        raise ValueError("No held-out images in manifest")
    metrics = pd.read_csv(output / "eval/per_image_metrics.csv")
    required = {"image_id", "group_id", "class_label", "split", "arm", "kernel", "clip", "seed", "run_id", *METRICS}
    if required - set(metrics):
        raise ValueError(f"Missing metric columns: {sorted(required - set(metrics))}")
    test = metrics[metrics.split == "test"].copy()
    keys = ["image_id", "run_id"]
    if test.duplicated(keys).any():
        raise ValueError("duplicate held-out image/run rows")
    expected = set(itertools.product(cases.index, evaluated))
    if set(test[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete or unknown evaluated held-out image/run pairings")
    values = test[list(METRICS)].to_numpy()
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Nonfinite or out-of-range held-out metric")
    for column in ("group_id", "class_label"):
        if not (test[column] == test.image_id.map(cases[column])).all():
            raise ValueError(f"Manifest mismatch: {column}")
    for run_id, frame in test.groupby("run_id", sort=False):
        config = evaluated[run_id]["config"]
        for name in ("arm", "kernel", "clip", "seed"):
            if not (frame[name] == config[name]).all():
                raise ValueError(f"Run/config mismatch: {run_id} {name}")
    return Context(root, output, manifest, locked, selection, seeds,
                   test[test.run_id.isin(selected)].copy(), test, digest)


def metric_tables(primary):
    """Each seed contributes one image mean, separately for all/class subsets."""
    by_seed = []
    for subset, frame in [("all", primary), *primary.groupby("class_label", sort=True)]:
        grouped = frame.groupby(["arm", "seed"])[list(METRICS)].mean().reset_index()
        grouped["n_images"] = frame.groupby(["arm", "seed"]).size().to_numpy()
        grouped["subset"], grouped["analysis"] = subset, "primary_selected"
        by_seed.append(grouped)
    by_seed = pd.concat(by_seed, ignore_index=True)
    summary = []
    for (subset, arm), frame in by_seed.groupby(["subset", "arm"], sort=True):
        for metric in METRICS:
            summary.append(dict(analysis="primary_selected", subset=subset, arm=arm,
                                metric=metric, mean=frame[metric].mean(), seed_sd=frame[metric].std(ddof=1),
                                n_seeds=len(frame), n_images=int(frame.n_images.iloc[0])))
    return by_seed, pd.DataFrame(summary)


def paired_uncertainty(paired, repetitions=BOOTSTRAP_REPETITIONS, bootstrap_unit='image'):
    """Main image bootstrap; optional image-weighted cluster sensitivity.

    Main intervals resample images after seed averaging. Cluster sensitivity
    resamples groups and retains every image, with image weighting unchanged.
    Neither the image nor seed interval is an independent-cohort uncertainty CI.
    """
    if paired.duplicated(["image_id", "seed"]).any():
        raise ValueError("duplicate image/seed delta")
    counts = paired.groupby("image_id").seed.nunique()
    if not len(counts) or counts.nunique() != 1 or counts.iloc[0] != paired.seed.nunique():
        raise ValueError("Incomplete paired seed/image deltas")
    images = paired.groupby(["image_id", "group_id", "class_label"], as_index=False).delta.mean()
    groups = images.groupby("group_id", sort=True).delta.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if bootstrap_unit == 'image':
        values = images.delta.to_numpy()
        draws = rng.integers(len(values), size=(repetitions, len(values)))
        bootstrap = values[draws].mean(1)
    elif bootstrap_unit == 'content_group':
        draws = rng.integers(len(groups), size=(repetitions, len(groups)))
        bootstrap = groups[:, 0][draws].sum(1) / groups[:, 1][draws].sum(1)
    else:
        raise ValueError('Unknown bootstrap unit')
    lower, upper = np.quantile(bootstrap, [.025, .975])
    seed_means = paired.groupby("seed", sort=True).delta.mean()
    n_seeds = len(seed_means)
    sd = seed_means.std(ddof=1)
    half = t.ppf(.975, n_seeds - 1) * sd / np.sqrt(n_seeds) if n_seeds > 1 else np.nan
    return dict(mean=images.delta.mean(), image_lower=lower, image_upper=upper,
                seed_lower=seed_means.mean() - half, seed_upper=seed_means.mean() + half,
                seed_delta_sd=sd, n_images=len(images), n_groups=len(groups), n_seeds=n_seeds,
                seeds=",".join(map(str, seed_means.index)), bootstrap_repetitions=repetitions,
                bootstrap_rng_seed=BOOTSTRAP_SEED, bootstrap_unit=bootstrap_unit,
                bootstrap_weighting='image')


def _paired(treatment, comparator):
    keys = ["image_id", "group_id", "class_label", "seed"]
    left = treatment[keys + ["dice", "run_id"]].rename(columns={"dice": "treatment_dice", "run_id": "treatment_run_id"})
    right = comparator[keys + ["dice", "run_id"]].rename(columns={"dice": "comparator_dice", "run_id": "comparator_run_id"})
    if left.duplicated(keys).any() or right.duplicated(keys).any():
        raise ValueError("duplicate configuration pairing")
    paired = left.merge(right, on=keys, validate="one_to_one", how="outer", indicator=True)
    if not paired._merge.eq("both").all():
        raise ValueError("Incomplete treatment/comparator pairing")
    paired["delta"] = paired.treatment_dice - paired.comparator_dice
    return paired.drop(columns="_merge")


def effect_tables(context):
    comparisons = []
    for treatment, comparator in [("E1", "E0"), ("E2", "E0"), ("E3", "E0"), ("E3", "E1"), ("E3", "E2")]:
        frame = _paired(context.primary[context.primary.arm == treatment],
                        context.primary[context.primary.arm == comparator])
        comparisons.append((f"{treatment}-{comparator}", "primary" if comparator == "E0" else "secondary_exploratory", frame))
    # Grid runs may have fewer seeds than selected final runs. Use precisely the
    # locked selection seeds on both sides, never silently drop an absent seed.
    specs = [("E3k3c2-E1k3", ("E3", 3, 2), ("E1", 3, 2)),
             ("E3k5c2-E1k5", ("E3", 5, 2), ("E1", 5, 2)),
             ("E3k3c2-E2c2", ("E3", 3, 2), ("E2", 3, 2)),
             ("E3k5c2-E2c2", ("E3", 5, 2), ("E2", 3, 2))]
    for label, treatment, comparator in specs:
        frames = []
        for arm, kernel, clip in (treatment, comparator):
            frame = context.evaluated[(context.evaluated.arm == arm) & (context.evaluated.kernel == kernel) &
                                      (context.evaluated["clip"] == clip) &
                                      context.evaluated.seed.isin(context.locked["selection_seeds"])]
            if set(frame.seed) != set(context.locked["selection_seeds"]):
                raise ValueError(f"Matched-config analysis requires --eval-all: {label}")
            frames.append(frame)
        comparisons.append((label, "secondary_exploratory", _paired(*frames)))
    estimates, paired_rows = [], []
    for label, analysis, frame in comparisons:
        frame = frame.assign(comparison=label, analysis=analysis)
        paired_rows.append(frame)
        for subset, data in [("all", frame), *frame.groupby("class_label", sort=True)]:
            estimates.append(dict(comparison=label, analysis=analysis, subset=subset,
                                  **paired_uncertainty(data)))
    return pd.DataFrame(estimates), pd.concat(paired_rows, ignore_index=True)


def robustness(paired):
    """Deterministic absolute-effect trimming; retain every seed for top images."""
    trimmed, influential = [], []
    for (comparison, analysis), frame in paired.groupby(["comparison", "analysis"], sort=True):
        images = frame.groupby(["image_id", "group_id", "class_label"], as_index=False).delta.mean()
        ordered = images.assign(abs_delta=images.delta.abs()).sort_values(
            ["abs_delta", "image_id"], ascending=[False, True], kind="stable")
        for n in (0, 2, 5):
            kept = ordered.iloc[n:]
            trimmed.append(dict(comparison=comparison, analysis=analysis, trim_n=n,
                                n_remaining=len(kept), mean=kept.delta.mean(),
                                removed_image_ids=";".join(ordered.image_id.iloc[:n])))
        for rank, row in enumerate(ordered.head(5).itertuples(), 1):
            seeds = frame[frame.image_id == row.image_id].copy()
            seeds["influence_rank"] = rank
            seeds["image_mean_delta"], seeds["image_abs_delta"] = row.delta, row.abs_delta
            influential.append(seeds)
    return pd.DataFrame(trimmed), pd.concat(influential, ignore_index=True)


def failure_table(context):
    rows = []
    selected_ids = {r["run_id"] for r in context.selection["selected"]}
    for run_id, frame in context.evaluated.groupby("run_id", sort=True):
        record = frame.iloc[0]
        rows.append(dict(run_id=run_id, arm=record.arm, kernel=record.kernel, clip=record["clip"],
                         seed=record.seed, selected=run_id in selected_ids,
                         analysis="primary_selected" if run_id in selected_ids else "secondary_exploratory",
                         failure_threshold=.05, n_images=len(frame), n_failures=int((frame.dice < .05).sum()),
                         failure_rate=(frame.dice < .05).mean()))
    return pd.DataFrame(rows)


def history_table(context):
    frames = []
    for record in context.selection["selected"]:
        history = pd.read_csv(context.output / "runs" / record["run_id"] / "history.csv")
        if history.epoch.duplicated().any() or not history.epoch.is_monotonic_increasing:
            raise ValueError("Nonmonotonic or duplicate learning-history epochs")
        if record["best_epoch"] not in set(history.epoch):
            raise ValueError("Retained epoch not present in learning history")
        history = history.assign(run_id=record["run_id"], arm=record["config"]["arm"],
                                 seed=record["config"]["seed"], kernel=record['config']['kernel'],
                                 clip=record['config']['clip'],best_epoch=record["best_epoch"],
                                 retained=history.epoch == record["best_epoch"], analysis="primary_selected")
        frames.append(history)
    return pd.concat(frames, ignore_index=True)


def grid_table(context):
    rows = []
    selected = {_config_key(c) for c in context.locked["selected_configs"]}
    for record in context.locked["candidates"]:
        config = record["config"]
        rows.append(dict(arm=config["arm"], kernel=config["kernel"], clip=config["clip"],
                         seed=config["seed"], best_val=record["best_val"], best_epoch=record["best_epoch"],
                         selected=_config_key(config) in selected, run_id=record["run_id"]))
    table = pd.DataFrame(rows)
    table["mean_best_val"] = table.groupby(["arm", "kernel", "clip"]).best_val.transform("mean")
    return table.sort_values(["arm", "kernel", "clip", "seed"])




def resources(context):
    records = {r["run_id"]: r for key in ("candidates", "selected", "evaluated")
               for r in context.selection.get(key, [])}
    rows = []
    for run_id, record in sorted(records.items()):
        path = context.output / "runs" / run_id / "history.csv"
        history = pd.read_csv(path)
        seconds = float(history.seconds.sum()) if "seconds" in history else np.nan
        rows.append(dict(run_id=run_id, device=record["config"].get("device", "unreported"),
                         epochs_completed=len(history), seconds=seconds,
                         seconds_per_epoch=seconds / len(history), hours=seconds / 3600))
    return pd.DataFrame(rows)


def describe_training_stability(history):
    """Describe empty predictions without dropping a run or changing selection."""
    empty=history.val_pos_frac.eq(0)
    trailing=0
    for value in empty.iloc[::-1]:
        if not value:
            break
        trailing+=1
    numeric_finite=bool(np.isfinite(history.select_dtypes(include=[np.number]).to_numpy()).all())
    if 'nonfinite' in history:
        numeric_finite &= not history.nonfinite.astype(str).str.lower().isin(['true','1']).any()
    return dict(epochs_completed=len(history),all_epochs_empty=bool(empty.all()),
                all_epochs_zero_dice=bool(history.val_dice.eq(0).all()),
                empty_epochs=','.join(map(str,history.loc[empty,'epoch'].astype(int))),
                empty_epochs_after1=','.join(map(str,history.loc[empty & history.epoch.ge(2),'epoch'].astype(int))),
                empty_epoch_count=int(empty.sum()),trailing_empty_epochs=trailing,
                terminal_empty_after_nonempty=bool(trailing and (~empty).any()),
                numeric_finite=bool(numeric_finite),last_val_dice=float(history.val_dice.iloc[-1]),
                last_val_pos_frac=float(history.val_pos_frac.iloc[-1]),
                history_best_val=float(history.val_dice.max()))


def training_stability_table(context):
    records={r['run_id']:r for key in ('candidates','selected','evaluated') for r in context.selection.get(key,[])}
    selected={r['run_id'] for r in context.selection['selected']}
    rows=[]
    for ident,record in sorted(records.items()):
        history=pd.read_csv(context.output/'runs'/ident/'history.csv')
        cfg=record['config']
        rows.append(dict(run_id=ident,arm=cfg['arm'],kernel=cfg['kernel'],clip=cfg['clip'],seed=cfg['seed'],
                         selected=ident in selected,best_val=record['best_val'],best_epoch=record['best_epoch'],
                         **describe_training_stability(history)))
    return pd.DataFrame(rows)


def recipe_acceptance(context):
    path=context.output/'recipe_acceptance_deviation.json'
    if not path.exists():
        return None
    value=json.loads(path.read_text(encoding='utf-8'))
    if value.get('recipe') != context.locked['recipe'] or not value.get('user_approved'):
        raise ValueError('Recipe acceptance provenance differs from the locked recipe')
    return dict(value,source=path.name,source_sha256=_sha(path))


def run(output, root=None, *, yishan_root=None, make_figures=True, feature_module_root=None):
    """Run after locked eval has completed; return named traceable DataFrames."""
    context = load_context(output, root)
    directory = context.output / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    yishan_root = Path(yishan_root) if yishan_root else context.root.parent / "Yishan"
    by_seed, summary = metric_tables(context.primary)
    effects, paired = effect_tables(context)
    group_intervals = []
    for (label, role), frame in paired.groupby(['comparison', 'analysis'], sort=True):
        for subset, data in [('all', frame), *frame.groupby('class_label', sort=True)]:
            group_intervals.append(dict(comparison=label, analysis=role, subset=subset,
                                        **paired_uncertainty(data, bootstrap_unit='content_group')))
    trimmed, influential = robustness(paired)
    descriptors, shifts, shift_summary, descriptor_methods = compute_descriptors(
        context.manifest, context.locked["selected_configs"], root=context.root,
        yishan_root=yishan_root, stem=context.locked["recipe"]["stem"],
        feature_module_root=feature_module_root)
    tables = dict(by_seed=by_seed, primary_summary=summary,
                  paired_intervals=effects[~effects.comparison.str.contains("k")].copy(),
                  matched_config_intervals=effects[effects.comparison.str.contains("k")].copy(),
                  content_group_intervals=pd.DataFrame(group_intervals),
                  paired_seed_images=paired,
                  paired_images=paired.groupby(["comparison", "analysis", "image_id", "group_id", "class_label"], as_index=False).delta.mean(),
                  run_failure_rates=failure_table(context), trimmed_effects=trimmed,
                  influential_images=influential, input_descriptors=descriptors,
                  input_shifts=shifts, input_shift_summary=shift_summary,
                  learning_history=history_table(context), grid_selection=grid_table(context),
                  training_resources=resources(context),
                  training_stability=training_stability_table(context))
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    methods = dict(selection_locked_sha256=context.lock_sha256,
                   metric_source_sha256=_sha(context.output / "eval/per_image_metrics.csv"),
                   manifest_sha256=_sha(context.root / "data/manifest.csv"),
                   primary="selected run IDs only", secondary="all evaluated matched configurations, locked selection seeds",
                   bootstrap=dict(repetitions=BOOTSTRAP_REPETITIONS, rng_seed=BOOTSTRAP_SEED,
                                  unit="image", statistic="image mean of seed-averaged deltas"),
                   content_group_sensitivity="uniform group resampling; retain all images; image-weighted statistic",
                   recipe_acceptance=recipe_acceptance(context),
                   training_stability="all runs retained; empty iff val_pos_frac==0; terminal duration descriptive, not an exclusion",
                   seed_interval="paired-seed Student t, ddof=1, 95%", descriptors=descriptor_methods)
    (directory / "methods.json").write_text(json.dumps(methods, indent=2, sort_keys=True) + "\n")
    if make_figures:
        from src.figures_v2 import run as figures
        figures(context.output, root=context.root)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_v2"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--yishan-root", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run(args.output, args.root, yishan_root=args.yishan_root, make_figures=not args.no_figures)
