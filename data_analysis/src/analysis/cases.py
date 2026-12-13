"""Rule-based case selection and original-resolution prediction comparisons."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def validate_predictions(root, metrics, manifest_rows):
    """Validate every returned prediction, including unselected cases/seeds."""
    root = Path(root).resolve()
    manifest = {row["image_id"]: row for row in manifest_rows}
    checked = 0
    for row in metrics.itertuples(index=False):
        if row.image_id not in manifest:
            raise ValueError(f"Prediction ID is absent from the manifest: {row.image_id}")
        relative = Path(row.pred_path)
        target = (root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(root):
            raise ValueError("Prediction paths must be project-relative")
        prediction = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
        source = manifest[row.image_id]
        shape = (int(source["orig_h"]), int(source["orig_w"]))
        if prediction is None or prediction.shape != shape or prediction.dtype != np.uint8:
            raise ValueError(f"Unreadable or non-native-size uint8 prediction: {target}")
        if not set(np.unique(prediction).tolist()).issubset({0, 255}):
            raise ValueError(f"Prediction must be a 0/255 binary PNG: {target}")
        checked += 1
    return {"prediction_rows_checked": checked, "unique_paths": metrics.pred_path.nunique()}


def select_cases(deltas):
    selections = []
    for arm, part in deltas.groupby("arm", sort=True):
        ordered = part.sort_values(["delta_dice", "image_id"])
        picked = set()
        for name, row in [("lowest_delta", ordered.iloc[0]), ("highest_delta", ordered.iloc[-1])]:
            selections.append({"arm": arm, "case_type": name, "image_id": row.image_id, "delta_dice": row.delta_dice})
            picked.add(row.image_id)
        typical = part.assign(distance=(part.delta_dice - part.delta_dice.median()).abs()).sort_values(["distance", "image_id"])
        remaining = typical[~typical.image_id.isin(picked)]
        row = remaining.iloc[0] if not remaining.empty else typical.iloc[0]
        selections.append({"arm": arm, "case_type": "typical_delta", "image_id": row.image_id, "delta_dice": row.delta_dice})
    return pd.DataFrame(selections, columns=["arm", "case_type", "image_id", "delta_dice"])


def plot_cases(root, manifest_rows, metrics, selections, output_path, representative_seed=0):
    """Show all four arms using the predeclared seed; never select the best seed."""
    root = Path(root).resolve()
    manifest = {row["image_id"]: row for row in manifest_rows}
    unique = selections.drop_duplicates("image_id")
    if unique.empty:
        raise ValueError("No cases to plot")
    fig, axes = plt.subplots(len(unique), 6, figsize=(18, 3 * len(unique)), squeeze=False)
    for axis_row, case in zip(axes, unique.itertuples(index=False)):
        row = manifest[case.image_id]
        image = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / row["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        axis_row[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axis_row[0].set_title(case.image_id)
        axis_row[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axis_row[1].set_title("Ground truth")
        for column, arm in enumerate(("E0", "E1", "E2", "E3"), 2):
            selected = metrics[(metrics.image_id == case.image_id) & (metrics.arm == arm) & (metrics.seed == representative_seed)]
            if len(selected) != 1:
                raise ValueError("Missing representative prediction")
            relative = Path(selected.iloc[0].pred_path)
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root):
                raise ValueError("Prediction paths must be relative to the project")
            prediction = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if prediction is None or prediction.shape != mask.shape or prediction.dtype != np.uint8:
                raise ValueError(f"Prediction must match the native image size: {path}")
            if not set(np.unique(prediction).tolist()).issubset({0, 255}):
                raise ValueError(f"Prediction must be a 0/255 binary PNG: {path}")
            axis_row[column].imshow(image, cmap="gray", vmin=0, vmax=255)
            if np.any(mask):
                axis_row[column].contour(mask, levels=[.5], colors=["lime"], linewidths=.8)
            if np.any(prediction):
                axis_row[column].contour(prediction > 0, levels=[.5], colors=["cyan"], linewidths=.8)
            axis_row[column].set_title(f"{arm} | seed {representative_seed} | Dice {selected.iloc[0].dice:.3f}")
        for ax in axis_row:
            ax.axis("off")
    fig.suptitle("Green: ground truth; cyan: prediction. Cases selected by mean paired effect across seeds.")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    return fig
