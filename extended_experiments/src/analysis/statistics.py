"""Locked metric/cohort validation for the current experiment."""
import numpy as np
import pandas as pd
ARMS = ("E0", "E1", "E2", "E3")
METRIC_COLUMNS = ("dice", "iou", "precision", "recall")


def validate_metrics(frame, manifest_rows, expected_seeds=(0, 1, 2), *, selection_lock=None,
                     selected_runs=None):
    required = {"image_id", "group_id", "class_label", "split", "arm", "seed", "run_id", "pred_path", *METRIC_COLUMNS}
    if selection_lock is not None:
        required.update(('kernel', 'clip'))
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing metric fields: {sorted(required - set(frame.columns))}")
    if selection_lock is not None:
        from src.analysis.model_source import validate_locked_runs
        if selected_runs is None:
            raise ValueError('Locked analysis requires selected final run records')
        run_map = validate_locked_runs(selected_runs, selection_lock)
        expected_seeds = tuple(selection_lock['final_seeds'])
        # Eval-all contains multiple settings with identical arm/seed identifiers.
        # Selection must therefore happen on run_id before checking pair uniqueness.
        frame = frame[frame.run_id.isin(run_map)].copy()
        for row in frame.itertuples(index=False):
            config = run_map[row.run_id]['config']
            if any(getattr(row, key) != config[key] for key in ('arm', 'seed', 'kernel', 'clip')):
                raise ValueError('Metric row configuration disagrees with selected run')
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
