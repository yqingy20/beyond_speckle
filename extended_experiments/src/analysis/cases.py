"""Current all-seed case tables and native-resolution prediction panels."""
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt


def case_score_table(metrics, selections, representative_seed=0):
    """Every selected case's seed scores, independent of the displayed overlay."""
    selected = selections.drop_duplicates('image_id')
    scores = metrics[metrics.image_id.isin(selected.image_id)].copy()
    keys = ['image_id', 'case_type'] + [k for k in ('delta', 'delta_dice') if k in selected]
    scores = scores.merge(selected[keys], on='image_id', validate='many_to_one')
    scores['displayed_overlay'] = scores.seed == representative_seed
    return scores.sort_values(['image_id', 'arm', 'seed']).reset_index(drop=True)


def plot_cases(root, manifest_rows, metrics, selections, output_path, representative_seed=0,
               *, prediction_reader=None, label_all_seeds=False):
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
            prediction = (cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if prediction_reader is None else
                          cv2.imdecode(np.frombuffer(prediction_reader(relative.as_posix()), np.uint8), cv2.IMREAD_UNCHANGED))
            if prediction is None or prediction.shape != mask.shape or prediction.dtype != np.uint8:
                raise ValueError(f"Prediction must match the native image size: {path}")
            if not set(np.unique(prediction).tolist()).issubset({0, 255}):
                raise ValueError(f"Prediction must be a 0/255 binary PNG: {path}")
            axis_row[column].imshow(image, cmap="gray", vmin=0, vmax=255)
            if np.any(mask):
                axis_row[column].contour(mask, levels=[.5], colors=["lime"], linewidths=.8)
            if np.any(prediction):
                axis_row[column].contour(prediction > 0, levels=[.5], colors=["cyan"], linewidths=.8)
            title = f"{arm} | seed {representative_seed}"
            if label_all_seeds:
                title = f"{arm} | overlay seed {representative_seed}"
                all_scores = metrics[(metrics.image_id == case.image_id) & (metrics.arm == arm)].sort_values('seed')
                if all_scores.seed.duplicated().any():
                    raise ValueError('Duplicate case seed scores')
                labels = [f's{r.seed}={r.dice:.3f}' for r in all_scores.itertuples()]
                title += '\nDice ' + '\n'.join(', '.join(labels[i:i+3]) for i in range(0, len(labels), 3))
            else:
                title += f" | Dice {selected.iloc[0].dice:.3f}"
            axis_row[column].set_title(title, fontsize=8 if label_all_seeds else None)
        for ax in axis_row:
            ax.axis("off")
    fig.suptitle("Green: ground truth; cyan: prediction. Cases selected by mean paired effect across seeds.")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    return fig
