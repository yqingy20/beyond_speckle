"""Publication figures for frozen image descriptors; no model metrics."""
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from src.analysis.dataset_v2 import CLASSES, SPLITS
from src.analysis.features import FEATURES
from src.data.preprocess import ARMS, preprocess

COLORS = {"benign": "#3274A1", "malignant": "#D78536"}
LABELS = {"contrast": "Lesion contrast (standardized mean gap)",
          "speckle_proxy": "Speckle proxy (normalized intensity SD)",
          "boundary_sharpness": "Boundary sharpness (normalized gradient)"}


def save_figure(fig, output, filename, caption, captions):
    fig.savefig(Path(output) / filename, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    captions[filename] = caption


def boxes(ax, arrays, labels, colors):
    finite = [np.asarray(x, dtype=float)[np.isfinite(np.asarray(x, dtype=float))] for x in arrays]
    plot = ax.boxplot(finite, tick_labels=[f"{name}\nn={len(x)}" for name, x in zip(labels, finite)],
                      patch_artist=True, widths=.55, medianprops={"color": "black"},
                      flierprops={"marker": ".", "markersize": 2.5, "alpha": .5})
    for box, color in zip(plot["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(.65)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)


def plot_shifts(shifts, output, captions, relative=False):
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), layout="constrained", sharey="row")
    for i, feature in enumerate(FEATURES):
        for j, split in enumerate(SPLITS):
            ax = axes[i, j]
            selections = [(arm, label) for arm in ARMS[1:] for label in CLASSES]
            column = f"relative_pct_{feature}" if relative else f"delta_{feature}"
            arrays = [shifts.loc[(shifts.split == split) & (shifts.arm == arm) & (shifts.class_label == label), column]
                      for arm, label in selections]
            boxes(ax, arrays, [f"{arm} {'B' if label=='benign' else 'M'}" for arm, label in selections],
                  [COLORS[label] for _, label in selections])
            ax.axhline(0, color="black", linewidth=.8, linestyle="--")
            ax.set_title(f"{split} | {feature}", fontsize=11)
            if relative and feature == "contrast":
                ax.set_yscale("symlog", linthresh=10)
                ax.set_title(f"{split} | {feature} (symlog)", fontsize=11)
            if j == 0:
                ax.set_ylabel("Change vs E0 (%)" if relative else f"Change vs E0\n{LABELS[feature]}", fontsize=9)
    fig.suptitle("Fixed preprocessing: paired per-image changes relative to E0", fontsize=16)
    name = "preprocess_relative_shift_distributions.png" if relative else "preprocess_shift_distributions.png"
    caption = ("Each box describes same-image changes for a fixed split/class/arm; B=benign (blue), M=malignant (orange). "
               "Box=Q25–Q75; black line=median; whiskers=1.5 IQR; dots=all outside observations; n=finite pairs. "
               "Dashed line=no change. Original GT and unchanged compute_features definitions are used. "
               + ("Percent=100*(processed-E0)/E0; zero baselines are missing. " if relative else "Absolute changes use the feature's original normalized units. ")
               + ("Contrast uses a symmetric-log y-axis, linear within +/-10%, so small baseline outliers remain visible without compressing the boxes. " if relative else "")
               + "Within each feature row, splits share the same y-axis scale. "
               + "Descriptive only; test is not used for parameter selection. Source: preprocess_feature_shift.csv.")
    save_figure(fig, output, name, caption, captions)


def plot_description(tables, output, captions):
    data = tables["data_description"]
    counts = tables["split_class_counts"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    bottom = np.zeros(3)
    for label in CLASSES:
        values = [int(counts.loc[(counts.split == split) & (counts.class_label == label), "n_images"].iloc[0]) for split in SPLITS]
        axes[0, 0].bar(SPLITS, values, bottom=bottom, label=label, color=COLORS[label])
        for i, v in enumerate(values):
            axes[0, 0].text(i, bottom[i]+v/2, str(v), ha="center", va="center", color="white")
        bottom += values
    axes[0, 0].set(title="Frozen split composition", ylabel="Images")
    axes[0, 0].legend()
    for ax, column, title in [(axes[0, 1], "orig_h", "Native image height (pixels)"),
                               (axes[0, 2], "orig_w", "Native image width (pixels)"),
                               (axes[1, 0], "foreground_fraction", "Lesion foreground / full image area")]:
        # Common bins are only a visualization convention, never a model parameter.
        bins = np.linspace(data[column].min(), data[column].max(), 26)
        for label in CLASSES:
            ax.hist(data.loc[data.class_label == label, column], bins=bins, histtype="step", linewidth=1.7,
                    label=label, color=COLORS[label])
        ax.set(title=title, ylabel="Images", xlabel="Fraction" if column == "foreground_fraction" else "Pixels")
        ax.legend(fontsize=8)
    dist = tables["duplicate_group_size_distribution"]
    dist = dist[(dist.split == "all") & (dist.class_label == "all")]
    axes[1, 1].bar(dist.group_size.astype(str), dist.n_groups, color="#668C85")
    for i, count in enumerate(dist.n_groups):
        axes[1, 1].text(i, count, str(count), ha="center", va="bottom")
    axes[1, 1].set(title="Retained content-group sizes", xlabel="Images per group", ylabel="Content groups")
    excluded = tables["excluded_images"].groupby("class_label").size().reindex(CLASSES, fill_value=0)
    axes[1, 2].bar(CLASSES, excluded, color=[COLORS[x] for x in CLASSES])
    for i, count in enumerate(excluded):
        axes[1, 2].text(i, count, str(count), ha="center", va="bottom")
    axes[1, 2].set(title="Excluded: cross-class content conflict", ylabel="Images (raw retained)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Dataset description | frozen manifest and original GT", fontsize=16)
    save_figure(fig, output, "dataset_overview.png",
        "Retained manifest composition, native-size distributions, GT foreground fractions, content-group sizes, and excluded classes. "
        "Histograms use 25 common equal-width bins, no image filtering. Groups represent image content matches, not verified patients. "
        "All excluded images belong to cross-class conflicts; raw files are retained. Sources: split_class_counts.csv, data_description.csv, "
        "duplicate_group_size_distribution.csv, excluded_images.csv.", captions)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, column, title in zip(axes, ("orig_h", "orig_w", "foreground_fraction"),
                                 ("Height (pixels)", "Width (pixels)", "Lesion area fraction")):
        selections = [(split, label) for split in SPLITS for label in CLASSES]
        boxes(ax, [data.loc[(data.split == s) & (data.class_label == c), column] for s, c in selections],
              [f"{s}\n{'B' if c=='benign' else 'M'}" for s, c in selections], [COLORS[c] for _, c in selections])
        ax.set_title(title)
    save_figure(fig, output, "size_area_by_split_class.png",
        "Native height, width and original GT area fraction by frozen split and class. B=benign, M=malignant. "
        "Boxes=Q25–Q75, line=median, whiskers=1.5 IQR, dots=outside observations, n=images. Source: data_description.csv.", captions)


def plot_original_features(tables, output, captions):
    original = tables["original_features"]
    tests = tables["mann_whitney_features"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 11), layout="constrained", sharey="row")
    for i, feature in enumerate(FEATURES):
        for j, split in enumerate(("all", *SPLITS)):
            part = original if split == "all" else original[original.split == split]
            boxes(axes[i, j], [part.loc[part.class_label == c, feature] for c in CLASSES], ["Benign", "Malignant"],
                  [COLORS[c] for c in CLASSES])
            test = tests[(tests.split == split) & (tests.feature == feature) & (tests.unit == "image")].iloc[0]
            axes[i, j].set_title(f"{split} | MW p={test.p_two_sided:.2g}\nHolm p={test.p_holm_three_features:.2g}", fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(LABELS[feature], fontsize=9)
    fig.suptitle("Original E0 features: benign and malignant distributions", fontsize=16)
    save_figure(fig, output, "original_features_by_class.png",
        "Original image feature distributions, overall and by split. Box=Q25–Q75, black line=median, whiskers=1.5 IQR; dots=outside values. "
        "n excludes only undefined feature values. MW=two-sided asymptotic Mann–Whitney U with tie correction and continuity correction; "
        "Holm adjusts three features within split. Image-level p-values are exploratory because content repeats remain. "
        "See content_group_median sensitivity rows in mann_whitney_features.csv. Sources: original_features.csv and mann_whitney_features.csv.", captions)
    correlations = tables["spearman_feature_pairs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, (a, b) in zip(axes, combinations(FEATURES, 2)):
        for label in CLASSES:
            part = original[original.class_label == label]
            ax.scatter(part[a], part[b], s=10, alpha=.45, color=COLORS[label], label=label, edgecolors="none")
        r = correlations[(correlations.split == "all") & (correlations.class_label == "all") &
                         (correlations.unit == "image") & (correlations.feature_a == a) & (correlations.feature_b == b)].iloc[0]
        ax.set(title=f"Spearman rho={r.spearman_rho:.3f}, n={r.n_pairs}\np={r.p_two_sided:.2g}",
               xlabel=a, ylabel=b)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, output, "original_feature_spearman.png",
        "Pairwise original-feature scatterplots; color denotes class. Rho and p use finite pairs over all retained images. "
        "Tests are exploratory; overall correlations can reflect class/size confounding. CSV also reports each split/class, content-group median "
        "sensitivity, and Holm adjustment across three pairs. Sources: original_features.csv and spearman_feature_pairs.csv.", captions)


def plot_representatives(root, selected, output, captions):
    for row in selected.to_dict("records"):
        image = cv2.imread(str(Path(root) / row["image_path"]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(Path(root) / row["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), layout="constrained")
        for ax, arm in zip(axes, ARMS):
            ax.imshow(preprocess(image, arm), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.contour(mask, levels=[.5], colors=["#FFD43B"], linewidths=.9)
            ax.set_title({"E0": "E0 | original", "E1": "E1 | median 3x3", "E2": "E2 | CLAHE", "E3": "E3 | median + CLAHE"}[arm])
            ax.axis("off")
        fig.suptitle(f"TRAIN {row['contrast_bin']} contrast | {row['image_id']} | {row['class_label']} | E0 contrast={row['contrast']:.3f}\n"
                     "Yellow: original GT contour | Same 0–255 display scale in all arms", fontsize=13)
        name = f"representative_{row['contrast_bin']}_{row['image_id']}.png"
        save_figure(fig, output, name,
            f"Train-only {row['contrast_bin']} contrast representative: {row['image_id']}, {row['class_label']}; "
            "chosen nearest its train-tertile median, deterministic image_id tie-break, distinct content groups. "
            "Preprocessing is at native size; yellow contours use the same original GT coordinates. Fixed display limits [0,255], no auto contrast. "
            "E3 applies median before CLAHE. Source: representative_train_images.csv and representative_selection_rule.json; no model predictions.", captions)


def make_figures(root, tables, output):
    captions = {}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    plot_shifts(tables["preprocess_feature_shift"], output, captions)
    plot_shifts(tables["preprocess_feature_shift"], output, captions, relative=True)
    plot_description(tables, output, captions)
    plot_original_features(tables, output, captions)
    plot_representatives(root, tables["representative_train_images"], output, captions)
    (Path(output) / "FIGURE_CAPTIONS.md").write_text("# Figure captions\n\n" +
        "\n\n".join(f"## {name}\n\n{caption}" for name, caption in captions.items()) + "\n")
    return captions
