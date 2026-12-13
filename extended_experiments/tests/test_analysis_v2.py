"""V2 statistics exercise synthetic fixtures only; no project results are read."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src import analysis_v2 as analysis
from src import input_features_v2 as inputs


def test_primary_bootstrap_resamples_images_with_unequal_content_groups():
    # Clustering the first three images changes the interval, even though the
    # image-weighted point estimate is identical. Main inference is image based.
    paired = pd.DataFrame([
        dict(image_id=f'i{i}', group_id='a' if i < 3 else 'b',
             class_label='benign', seed=s, delta=value + offset)
        for i, value in enumerate([-.8, -.5, .1, .9])
        for s, offset in enumerate([-.02, 0., .02])
    ])
    estimate = analysis.paired_uncertainty(paired, repetitions=5000)
    assert estimate['mean'] == pytest.approx(-.075)
    assert estimate['image_lower'] == pytest.approx(-.65)
    assert estimate['image_upper'] == pytest.approx(.55)
    assert estimate['n_images'] == 4 and estimate['n_seeds'] == 3
    assert estimate['bootstrap_unit'] == 'image'


def test_cluster_bootstrap_remains_explicit_image_weighted_sensitivity():
    paired = pd.DataFrame([
        dict(image_id=f'i{i}', group_id='a' if i < 3 else 'b',
             class_label='benign', seed=s, delta=value)
        for i, value in enumerate([-.8, -.5, .1, .9]) for s in (0, 1, 2)
    ])
    estimate = analysis.paired_uncertainty(paired, repetitions=5000,
                                         bootstrap_unit='content_group')
    assert estimate['mean'] == pytest.approx(-.075)
    assert estimate['image_lower'] == pytest.approx(-.4)
    assert estimate['image_upper'] == pytest.approx(.9)
    assert estimate['bootstrap_unit'] == 'content_group'
    assert estimate['bootstrap_weighting'] == 'image'


@pytest.fixture
def fixture_project(tmp_path):
    root = tmp_path / "Qingyu"
    output = root / "results_v2"
    output.mkdir(parents=True)
    (root / "data").mkdir()
    rng = np.random.default_rng(77)
    rows = []
    for i, split in enumerate(["train", "train", "val", "val"] + ["test"] * 8):
        image_id = f"image_{i:02d}"
        image = rng.integers(15, 230, (64, 80), dtype=np.uint8)
        mask = np.zeros_like(image)
        mask[24:40, 32:48] = 255
        for name, array in [("image", image), ("mask", mask)]:
            cv2.imwrite(str(root / "data" / f"{image_id}_{name}.png"), array)
        rows.append(dict(image_id=image_id, group_id=f"g{i // 2}",
                         class_label="benign" if i % 2 else "malignant", split=split,
                         image_path=f"data/{image_id}_image.png",
                         mask_path=f"data/{image_id}_mask.png", orig_h=64, orig_w=80))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "data/manifest.csv", index=False)
    specs = [("E0", 3, 2), ("E1", 3, 2), ("E1", 5, 2),
             ("E2", 3, 2), ("E2", 3, 3), ("E3", 3, 2),
             ("E3", 5, 2), ("E3", 3, 3), ("E3", 5, 3)]
    selected_specs = {("E0", 3, 2), ("E1", 5, 2), ("E2", 3, 2), ("E3", 3, 2)}
    seeds = [2, 5, 9]
    records, selected, metrics = [], [], []
    for arm, kernel, clip in specs:
        for seed_index, seed in enumerate(seeds):
            run_id = f"{arm}_k{kernel}_c{clip}_s{seed}"
            config = dict(arm=arm, kernel=kernel, clip=clip, seed=seed, stem=2, width=8,
                          epochs=3, lr=.001, device="cpu", batch=16)
            record = dict(config=config, run_id=run_id, best_val=.6 + seed_index * .01,
                          best_epoch=2, checkpoint_sha256="0" * 64)
            records.append(record)
            if (arm, kernel, clip) in selected_specs:
                selected.append(record)
            run_dir = output / "runs" / run_id
            run_dir.mkdir(parents=True)
            pd.DataFrame(dict(epoch=[1, 2, 3], loss=[.9, .8, .7], val_dice=[.4, .6, .59],
                              val_loss=[.9, .8, .8], val_pos_frac=[.1] * 3,
                              val_max_prob=[.8] * 3, grad_norm=[.2] * 3,
                              lr=[.001, .0008, .0005], seconds=[1.] * 3)).to_csv(run_dir / "history.csv", index=False)
            for row in manifest.query("split == 'test'").to_dict("records"):
                i = int(row["image_id"].split("_")[1]) - 4
                effect = {"E0": 0., "E1": .03, "E2": .05, "E3": .07}[arm]
                score = .3 + .04 * i + .01 * seed_index + effect + .001 * kernel
                pred = np.zeros((64, 80), dtype=np.uint8)
                pred[24:40, 32:48] = 255
                pred_path = run_dir / f"{row['image_id']}.png"
                cv2.imwrite(str(pred_path), pred)
                metrics.append(dict(**{k: row[k] for k in ["image_id", "group_id", "class_label", "split"]},
                                arm=arm, kernel=kernel, clip=clip, seed=seed, run_id=run_id,
                                dice=score, iou=score * .8, precision=score + .02,
                                recall=score + .03, pred_path=str(pred_path)))
    locked = dict(protocol_version=2, recipe=dict(stem=2, width=8, epochs=3),
                  selection_seeds=seeds, final_seeds=seeds, candidates=records,
                  candidate_summary=[], selected_configs=[dict(arm=a, kernel=k, clip=c)
                                                          for a, k, c in sorted(selected_specs)])
    payload = json.dumps(locked, sort_keys=True, separators=(",", ":")).encode()
    locked["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    locked_bytes = json.dumps(locked, indent=2).encode()
    (output / "selection_locked.json").write_bytes(locked_bytes)
    digest = hashlib.sha256(locked_bytes).hexdigest()
    (output / "selection_locked.sha256").write_text(digest + "\n")
    (output / "selection.json").write_text(json.dumps(dict(candidates=records, selected=selected,
                                                          evaluated=records, selection_locked_sha256=digest)))
    (output / "eval").mkdir()
    pd.DataFrame(metrics).to_csv(output / "eval/per_image_metrics.csv", index=False)
    frozen_root = tmp_path / "Yishan"
    frozen_dir = frozen_root / "results/analysis_v2"
    frozen_dir.mkdir(parents=True)
    (frozen_root / "results/analysis").mkdir()
    frozen_features = []
    frozen_module = inputs.load_frozen_features(PROJECT)
    for row in rows:
        image = cv2.imread(str(root / row["image_path"]), 0)
        mask = cv2.imread(str(root / row["mask_path"]), 0)
        frozen_features.append({**row, "arm": "E0", **frozen_module.compute_features(image, mask)})
    pd.DataFrame(frozen_features).to_csv(frozen_dir / "features_e0_e3.csv", index=False)
    bins = frozen_module.fit_feature_bins(frozen_features, rows)
    (frozen_root / "results/analysis/feature_bins_train.json").write_text(json.dumps(bins))
    return root, output, frozen_root, manifest


def test_selected_run_ids_and_dynamic_seeds(fixture_project):
    root, output, _, manifest = fixture_project
    context = analysis.load_context(output, root)
    assert context.seeds == (2, 5, 9)
    assert len(context.primary) == 8 * 4 * 3
    assert set(context.primary.query("arm == 'E1'").kernel) == {5}
    assert set(context.primary.query("arm == 'E3'").kernel) == {3}
    assert len(context.evaluated) == 8 * 9 * 3
    by_seed, summary = analysis.metric_tables(context.primary)
    assert set(by_seed.seed) == {2, 5, 9}
    row = summary.query("arm == 'E0' and subset == 'all' and metric == 'dice'").iloc[0]
    expected = context.primary.query("arm == 'E0'").groupby("seed").dice.mean()
    assert row["mean"] == pytest.approx(expected.mean())
    assert row.seed_sd == pytest.approx(expected.std(ddof=1))


def test_pairing_rejects_duplicates_missing_and_lock_changes(fixture_project):
    root, output, _, _ = fixture_project
    path = output / "eval/per_image_metrics.csv"
    frame = pd.read_csv(path)
    pd.concat([frame, frame.iloc[[0]]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        analysis.load_context(output, root)
    frame.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.load_context(output, root)
    frame.to_csv(path, index=False)
    with (output / "selection_locked.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="hash"):
        analysis.load_context(output, root)


def test_two_uncertainties_and_group_bootstrap_are_image_weighted():
    frame = pd.DataFrame([dict(image_id=f"i{i}", group_id=f"g{i // 2}",
                               class_label="benign", seed=s, delta=d + v)
                          for i, d in enumerate([-.1, .2, .3, .5])
                          for s, v in [(2, -.04), (5, 0.), (9, .04)]])
    images = frame.groupby(["image_id", "group_id", "class_label"], as_index=False).delta.mean()
    estimate = analysis.paired_uncertainty(frame, bootstrap_unit='content_group')
    sums = images.groupby("group_id").delta.agg(["sum", "size"]).to_numpy()
    draws = np.random.default_rng(20261203).integers(2, size=(5000, 2))
    ci = np.quantile(sums[:, 0][draws].sum(1) / sums[:, 1][draws].sum(1), [.025, .975])
    assert estimate["image_lower"] == pytest.approx(ci[0])
    assert estimate["image_upper"] == pytest.approx(ci[1])
    half = t.ppf(.975, 2) * np.std([-.04, 0., .04], ddof=1) / np.sqrt(3)
    assert estimate["seed_lower"] == pytest.approx(images.delta.mean() - half)
    assert estimate["seed_upper"] == pytest.approx(images.delta.mean() + half)
    assert estimate["n_seeds"] == 3


def test_secondary_uses_common_grid_seeds_and_robustness(fixture_project):
    root, output, _, _ = fixture_project
    context = analysis.load_context(output, root)
    effects, paired = analysis.effect_tables(context)
    secondary = effects.query("analysis == 'secondary_exploratory' and subset == 'all'")
    assert len(secondary) == 6  # two selected-arm and four matched-config contrasts
    matched = secondary.query("comparison == 'E3k3c2-E1k3'").iloc[0]
    assert matched["mean"] == pytest.approx(.04)
    trimming, influential = analysis.robustness(paired)
    assert set(trimming.trim_n) == {0, 2, 5}
    assert influential.groupby("comparison").image_id.nunique().eq(5).all()
    assert set(influential.seed) == {2, 5, 9}


def test_extra_final_seeds_do_not_enter_secondary_grid(fixture_project):
    root, output, _, _ = fixture_project
    selection = json.loads((output / "selection.json").read_text())
    locked = json.loads((output / "selection_locked.json").read_text())
    metrics = pd.read_csv(output / "eval/per_image_metrics.csv")
    additional_rows, additional_records = [], []
    for record in selection["selected"]:
        if record["config"]["seed"] != 2:
            continue
        for seed in [11, 14]:
            copy = json.loads(json.dumps(record))
            copy["config"]["seed"] = seed
            copy["run_id"] = record["run_id"] + f"_extra{seed}"
            additional_records.append(copy)
            rows = metrics[metrics.run_id == record["run_id"]].copy()
            rows["seed"], rows["run_id"] = seed, copy["run_id"]
            additional_rows.append(rows)
    selection["selected"].extend(additional_records)
    selection["evaluated"].extend(additional_records)
    locked["final_seeds"].extend([11, 14])
    locked.pop("payload_sha256")
    locked["payload_sha256"] = hashlib.sha256(json.dumps(locked, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    locked_bytes = json.dumps(locked, indent=2).encode()
    (output / "selection_locked.json").write_bytes(locked_bytes)
    digest = hashlib.sha256(locked_bytes).hexdigest()
    (output / "selection_locked.sha256").write_text(digest)
    selection["selection_locked_sha256"] = digest
    (output / "selection.json").write_text(json.dumps(selection))
    pd.concat([metrics, *additional_rows], ignore_index=True).to_csv(output / "eval/per_image_metrics.csv", index=False)
    effects, _ = analysis.effect_tables(analysis.load_context(output, root))
    assert set(effects[~effects.comparison.str.contains("k")].n_seeds) == {5}
    assert set(effects[effects.comparison.str.contains("k")].n_seeds) == {3}


def test_failure_threshold_is_strict_and_all_runs_retained(fixture_project):
    root, output, _, _ = fixture_project
    context = analysis.load_context(output, root)
    context.evaluated.loc[context.evaluated.index[:2], "dice"] = [.049, .05]
    failure = analysis.failure_table(context)
    row = failure[failure.run_id == context.evaluated.iloc[0].run_id].iloc[0]
    assert row.n_failures == 1 and row.failure_rate == pytest.approx(1 / 8)
    assert row["clip"] == 2
    assert len(failure) == 27


def test_network_input_and_frozen_native_definitions(fixture_project):
    root, output, frozen_root, manifest = fixture_project
    context = analysis.load_context(output, root)
    descriptors, shifts, summary, methods = inputs.compute_descriptors(
        manifest, context.locked["selected_configs"], root=root, yishan_root=frozen_root,
        feature_module_root=PROJECT, stem=2)
    assert set(descriptors.scale) == {"native", "letterbox256", "learned_stem2", "learned_stem4"}
    assert len(descriptors) == len(manifest) * 4 * 4
    frozen = pd.read_csv(frozen_root / "results/analysis_v2/features_e0_e3.csv")
    native = descriptors.query("arm == 'E0' and scale == 'native'").sort_values("image_id")
    np.testing.assert_allclose(native.speckle_proxy, frozen.sort_values("image_id").speckle_proxy)
    assert set(summary.feature) == {"contrast", "speckle_proxy", "boundary_sharpness"}
    assert {"relative_median", "relative_q25", "relative_q75", "relative_iqr"} <= set(summary)
    assert "requant" in methods["pooled_intensity_rule"]
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    pooled, _ = inputs.pool_grid(image, np.zeros_like(image), 2)
    np.testing.assert_allclose(pooled, [[2.5, 4.5], [10.5, 12.5]])


def test_full_pipeline_writes_traceable_pdfs_and_all_seed_cases(fixture_project):
    root, output, frozen_root, _ = fixture_project
    tables = analysis.run(output, root=root, yishan_root=frozen_root,
                          feature_module_root=PROJECT)
    assert {"primary_summary", "paired_intervals", "matched_config_intervals", "run_failure_rates",
            "trimmed_effects", "influential_images", "input_shift_summary"} <= set(tables)
    for name in ["main_results", "learning", "contrast", "cases", "image_shifts"]:
        assert (output / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (output / "figures" / f"{name}_source.csv").exists()
    cases = pd.read_csv(output / "figures/cases_source.csv")
    assert set(cases.seed) == {2, 5, 9}
    assert cases.groupby(["image_id", "arm"]).seed.nunique().eq(3).all()
    assert set(cases.displayed_seed) == {2}  # fixed smallest declared seed
    # This fixture has only positive E3-E0 effects: never call a gain a loss.
    assert set(cases.case_rule) == {'Largest gain', 'Nearest zero'}
    assert cases.groupby('case_rule').group_id.first().nunique() == 2
    status = pd.read_csv(output / 'figures/cases_selection_status.csv')
    loss = status[status.case_rule == 'Largest loss'].iloc[0]
    assert not loss.available and 'negative' in loss.reason
    assert (output / 'analysis/content_group_intervals.csv').exists()
    main_source=pd.read_csv(output/'figures/main_results_source.csv')
    learning_source=pd.read_csv(output/'figures/learning_source.csv')
    for source in (main_source,learning_source):
        assert {'kernel','clip'} <= set(source)
        assert set(source.loc[source.arm=='E1','kernel'])=={5}
        assert set(source.loc[source.arm=='E3','kernel'])=={3}
    methods = json.loads((output / "analysis/methods.json").read_text())
    assert "matched configurations" in methods["secondary"]
    assert methods["bootstrap"]["repetitions"] == 5000
    assert not (output / "RESULTS_V2.md").exists()
    assert not (output / "analysis/spearman.csv").exists()


def test_methods_record_user_approved_strict_pilot_deviation(fixture_project):
    root, output, frozen_root, _ = fixture_project
    recipe=json.loads((output/'selection_locked.json').read_text())['recipe']
    record=dict(strict_pilot_passed=False,user_approved=True,user_decision='Accept round 3 recipe',
                deviation='seed1 epoch2 had zero validation Dice and zero positive fraction during warmup',
                mean_best_val=.7582548396,sd_best_val=.0032731050,recipe=recipe)
    (output/'recipe_acceptance_deviation.json').write_text(json.dumps(record))
    tables=analysis.run(output,root=root,yishan_root=frozen_root,make_figures=False,
                        feature_module_root=PROJECT)
    methods = json.loads((output / "analysis/methods.json").read_text())
    acceptance = methods["recipe_acceptance"]
    assert not acceptance["strict_pilot_passed"]
    assert acceptance["user_approved"] and "seed1 epoch2" in acceptance["deviation"]
    assert acceptance["mean_best_val"] == record["mean_best_val"]
    assert acceptance["sd_best_val"] == record["sd_best_val"]
    assert len(tables['training_stability']) == 27
    assert set(tables['training_stability'].run_id)==set(analysis.load_context(output,root).evaluated.run_id)


def test_stability_retains_all_background_and_terminal_collapse_evidence():
    frame=pd.DataFrame(dict(epoch=[1,2,3,4],val_dice=[.3,.4,0.,0.],
                            val_pos_frac=[.1,.1,0.,0.],loss=[1.,.9,.8,.7],nonfinite=False))
    row=analysis.describe_training_stability(frame)
    assert not row['all_epochs_empty'] and row['terminal_empty_after_nonempty']
    assert row['empty_epochs']=='3,4' and row['trailing_empty_epochs']==2
    frame['val_dice']=0.
    frame['val_pos_frac']=0.
    row=analysis.describe_training_stability(frame)
    assert row['all_epochs_empty'] and row['all_epochs_zero_dice']
    assert not row['terminal_empty_after_nonempty']
    assert row['empty_epochs_after1']=='2,3,4' and row['numeric_finite']

