"""Publication PDFs drawn only from traceable post-lock v2 tables and saved PNGs."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.analysis_v2 import load_context

PALETTE = dict(E0="#33465a", E1="#138079", E2="#bc6531", E3="#72539a")
LABELS = dict(contrast="Lesion contrast", speckle_proxy="Background patch SD",
              boundary_sharpness="Boundary gradient")


def _setup():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})


def _save(fig, name, source, destination):
    source.to_csv(destination / f"{name}_source.csv", index=False)
    fig.savefig(destination / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _config_text(arm,kernel,clip):
    if arm=='E0':
        return 'raw'
    if arm=='E1':
        return f'k{int(kernel)}'
    if arm=='E2':
        return f'c{float(clip):g}'
    return f'k{int(kernel)},c{float(clip):g}'


def _main(directory, destination):
    seeds = pd.read_csv(directory / "by_seed.csv").query("subset == 'all'")
    summary = pd.read_csv(directory / "primary_summary.csv").query("subset == 'all'")
    grid=pd.read_csv(directory/'grid_selection.csv')
    configs=grid.loc[grid.selected.astype(str).str.lower().eq('true'),['arm','kernel','clip']].drop_duplicates()
    seeds=seeds.merge(configs,on='arm',validate='many_to_one')
    labels=[]
    for arm in PALETTE:
        cfg=configs.loc[configs.arm.eq(arm)].iloc[0]
        labels.append(f"{arm}\n{_config_text(arm,cfg['kernel'],cfg['clip'])}")
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.45), layout="constrained")
    for ax, metric in zip(axes, ["dice", "iou", "precision", "recall"]):
        for x, arm in enumerate(PALETTE):
            row = summary[(summary.arm == arm) & (summary.metric == metric)].iloc[0]
            ax.errorbar(x, row["mean"], yerr=row.seed_sd, color=PALETTE[arm], fmt="_", ms=14,
                        capsize=3, linewidth=1.4, zorder=3)
            values = seeds[seeds.arm == arm].sort_values("seed")
            offsets = np.linspace(-.16, .16, len(values)) if len(values) > 1 else [0]
            for offset, record in zip(offsets, values.itertuples()):
                ax.scatter(x + offset, getattr(record, metric), s=12, color=PALETTE[arm],
                           marker=["o", "s", "^", "D", "v", "P"][list(values.seed).index(record.seed) % 6])
        ax.set(xticks=range(4), xticklabels=labels, title='IoU' if metric == 'iou' else metric.capitalize(), ylim=(0, 1))
        ax.tick_params(axis='x',labelsize=7)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Seed image-mean score")
    fig.suptitle("Primary selected configurations: mean ± seed SD", fontsize=9)
    handles = [Line2D([], [], marker=["o", "s", "^", "D", "v", "P"][i % 6], linestyle="", color="#485863",
                      label=f"Seed {seed}", markersize=4) for i, seed in enumerate(sorted(seeds.seed.unique()))]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    _save(fig, "main_results", seeds.merge(summary[["arm", "metric", "mean", "seed_sd"]], on="arm"), destination)


def _learning(directory, destination):
    data = pd.read_csv(directory / "learning_history.csv")
    seeds = sorted(data.seed.unique())
    fig, axes = plt.subplots(4, len(seeds), figsize=(7.0, 5.3), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for i, arm in enumerate(PALETTE):
        for j, seed in enumerate(seeds):
            frame = data[(data.arm == arm) & (data.seed == seed)].sort_values("epoch")
            ax = axes[i, j]
            ax.plot(frame.epoch, frame.val_dice, color=PALETTE[arm], lw=1)
            retained = frame[frame.retained.astype(str).str.lower() == "true"]
            ax.scatter(retained.epoch, retained.val_dice, color=PALETTE[arm], s=20, marker="*")
            cfg=_config_text(arm,frame.kernel.iloc[0],frame['clip'].iloc[0])
            ax.set_title(f"{arm} {cfg} / s{seed}\nkept epoch {int(frame.best_epoch.iloc[0])}", fontsize=7)
            ax.grid(alpha=.15)
            if i == 3:
                ax.set_xlabel("Epoch")
            if j == 0:
                ax.set_ylabel("Validation Dice")
    fig.suptitle("Selected runs; stars mark validation-selected checkpoints", fontsize=9)
    _save(fig, "learning", data, destination)


def _contrast(directory, destination):
    selected = pd.read_csv(directory / "paired_intervals.csv").query("subset == 'all'")
    matched = pd.read_csv(directory / "matched_config_intervals.csv").query("subset == 'all'")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    grid = pd.read_csv(directory / 'grid_selection.csv')
    configurations = grid[grid.selected.astype(str).str.lower().eq('true')].drop_duplicates('arm').set_index('arm')
    settings = '; '.join(f"{arm} {_config_text(arm, configurations.loc[arm, 'kernel'], configurations.loc[arm, 'clip'])}"
                         for arm in PALETTE)
    fig.suptitle('Selected settings: ' + settings, fontsize=8)
    selected_n=','.join(map(str,sorted(selected.n_seeds.unique())))
    matched_n=','.join(map(str,sorted(matched.n_seeds.unique())))
    for ax, data, title in [(axes[0], selected, f"Selected: n={selected_n} paired seeds\nPrimary vs E0; others secondary"),
                            (axes[1], matched, f"Matched: n={matched_n} paired seeds\nSecondary/exploratory")]:
        for i, record in enumerate(data.itertuples()):
            color = PALETTE[record.comparison[:2]]
            for offset, lower, upper, marker, width in [(-.10, record.image_lower, record.image_upper, "o", 2.4),
                                                       (.10, record.seed_lower, record.seed_upper, "s", 1.0)]:
                ax.plot([lower, upper], [i + offset] * 2, color=color, lw=width)
                ax.scatter(record.mean, i + offset, color=color, marker=marker, s=15)
        ax.axvline(0, color=".5", lw=.7, ls=":")
        ax.set(yticks=range(len(data)), yticklabels=data.comparison, xlabel="Paired Dice change", title=title)
        ax.tick_params(axis="y", labelsize=7)
        ax.invert_yaxis()
    fig.legend(handles=[Line2D([], [], marker="o", lw=2.4, color="#485863", label="Image bootstrap 95% CI"),
                        Line2D([], [], marker="s", lw=1, color="#485863", label="Paired-seed t 95% CI")],
               loc="outside lower center", ncol=2, frameon=False)
    _save(fig, "contrast", pd.concat([selected, matched], ignore_index=True), destination)


def _read(path, root):
    path = Path(path)
    image = cv2.imread(str(path if path.is_absolute() else root / path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable figure image: {path}")
    return image


def _contour(ax, mask, color):
    for curve in cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        points = np.concatenate([curve[:, 0], curve[:1, 0]], axis=0)
        ax.plot(points[:, 0], points[:, 1], color=color, lw=.8)


def _cases(context, directory, destination):
    deltas = pd.read_csv(directory / "paired_images.csv").query("comparison == 'E3-E0'").sort_values(["delta", "image_id"])
    choices, used_groups = [], set()
    for label, ordered in [('Largest gain', deltas[deltas.delta.gt(0)].sort_values(['delta','image_id'], ascending=[False,True])),
                           ('Largest loss', deltas[deltas.delta.lt(0)].sort_values(['delta','image_id'])),
                           ('Nearest zero', deltas.assign(abs_delta=deltas.delta.abs()).sort_values(['abs_delta','image_id']))]:
        available = ordered[~ordered.group_id.isin(used_groups)]
        if available.empty:
            choices.append((label, None))
            continue
        choice = available.iloc[0]
        choices.append((label, choice))
        used_groups.add(choice.group_id)
    manifest = context.manifest.set_index("image_id")
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.0), layout="constrained")
    source, statuses = [], []
    for axes_row, (label, choice) in zip(axes, choices):
        reason = {'Largest gain': 'positive-effect case', 'Largest loss': 'negative-effect case',
                  'Nearest zero': 'nearest-zero case'}[label]
        if choice is None:
            for ax in axes_row:
                ax.set_axis_off()
            axes_row[0].text(.5, .5, f'{label} unavailable:\nno eligible {reason}\nin unused content groups',
                             ha='center', va='center', transform=axes_row[0].transAxes, fontsize=8)
            statuses.append(dict(case_rule=label, available=False, reason=reason + ' unavailable in unused groups'))
            continue
        statuses.append(dict(case_rule=label, available=True, reason=reason,
                             image_id=choice.image_id, group_id=choice.group_id, image_mean_delta=choice.delta))
        image_id = choice.image_id
        frame = context.primary[(context.primary.image_id == image_id) & context.primary.arm.isin(["E0", "E3"])].copy()
        pivot = frame.pivot(index="seed", columns="arm", values="dice").sort_index()
        displayed_seed = 0 if 0 in context.seeds else min(context.seeds)
        frame = frame.assign(case_rule=label, image_mean_delta=choice.delta, displayed_seed=displayed_seed)
        source.append(frame)
        truth_row = manifest.loc[image_id]
        image = _read(truth_row.image_path, context.root)
        truth = _read(truth_row.mask_path, context.root)
        for ax in axes_row:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            _contour(ax, truth, "#51d8c5")
        axes_row[0].set_title(f"{label}: {image_id}\nmean Δ={choice.delta:.3f}", fontsize=7)
        axes_row[0].set_xlabel("Annotation", fontsize=7)
        for ax, arm in zip(axes_row[1:], ["E0", "E3"]):
            record = frame[(frame.arm == arm) & (frame.seed == displayed_seed)].iloc[0]
            _contour(ax, _read(record.pred_path, context.root), "#ff9b4b")
            cfg=_config_text(arm,record['kernel'],record['clip'])
            ax.set_title(f"{arm} ({cfg})\nshown prediction seed {displayed_seed}", fontsize=7)
            labels = [f"s{s}: {pivot.loc[s, arm]:.3f}" for s in pivot.index]
            ax.set_xlabel("Dice: " + "  ".join(labels[:3]) + ("\n" + "  ".join(labels[3:]) if len(labels) > 3 else ""), fontsize=6.5)
    fig.suptitle("Exploratory cases by seed-mean E3−E0; all seed Dice shown", fontsize=9)
    pd.DataFrame(statuses).to_csv(destination / 'cases_selection_status.csv', index=False)
    _save(fig, "cases", pd.concat(source, ignore_index=True), destination)


def _shifts(directory, destination, current_stem):
    data = pd.read_csv(directory / "input_shift_summary.csv")
    # Keep native, letterbox and every requested learned grid visible; selected
    # stem=4 naturally yields one learned panel rather than a duplicate panel.
    scales = ["native", "letterbox256", *sorted(s for s in data.scale.unique() if s.startswith("learned"))]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), layout="constrained")
    markers = ["o", "s", "^", "D"]
    for ax, (feature, label) in zip(axes, LABELS.items()):
        for index, arm in enumerate(["E1", "E2", "E3"]):
            frame = data[(data.feature == feature) & (data.arm == arm)].set_index("scale").reindex(scales)
            x = np.arange(len(scales)) + (index - 1) * .13
            ax.errorbar(x, frame.relative_median, yerr=[frame.relative_median - frame.relative_q25,
                                                       frame.relative_q75 - frame.relative_median],
                        color=PALETTE[arm], marker=markers[index], ms=3, lw=.8, capsize=2, label=arm)
        ax.axhline(0, color=".5", ls=":", lw=.7)
        scale_labels = []
        for scale in scales:
            if scale.startswith('learned_stem'):
                value = int(scale.removeprefix('learned_stem'))
                role = 'current/legacy' if value == current_stem == 4 else 'current' if value == current_stem else 'legacy'
                scale_labels.append(f'stem {value}\n{role}')
            else:
                scale_labels.append(scale.replace('letterbox256', '256 input'))
        ax.set(xticks=range(len(scales)), xticklabels=scale_labels,
               title=label, ylabel="(arm − E0) / E0")
        ax.tick_params(axis="x", rotation=35, labelsize=7)
    axes[0].legend(frameon=False)
    fig.suptitle("Exploratory input sensitivity: median and interquartile range", fontsize=9)
    _save(fig, "image_shifts", data, destination)


def run(output, root=None):
    context = load_context(output, root)
    directory, destination = context.output / "analysis", context.output / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    _setup()
    _main(directory, destination)
    _learning(directory, destination)
    _contrast(directory, destination)
    _cases(context, directory, destination)
    _shifts(directory, destination, context.locked['recipe']['stem'])
    (destination / "FIGURE_SOURCES.md").write_text(
        "# Figure sources and uncertainty\n\n"
        "All PDFs are 7-inch full double-column figures; fonts are embedded. Source CSVs are unrounded.\n\n"
        "| Figure | Traceable CSV | Meaning |\n| --- | --- | --- |\n"
        "| main_results.pdf | main_results_source.csv | Primary selected runs; image means per seed, mean ± sample seed SD. |\n"
        "| learning.pdf | learning_source.csv | Every selected arm/seed validation curve; retained epoch starred. |\n"
        "| contrast.pdf | contrast_source.csv | Primary E1/E2/E3−E0 and labeled secondary/exploratory comparisons; 95% image bootstrap and paired-seed t CIs. |\n"
        "| cases.pdf | cases_source.csv; cases_selection_status.csv | Exploratory largest positive gain/negative loss/nearest-zero seed-mean E3−E0; unavailable categories explicitly marked; distinct groups, image_id ties; fixed seed0 (or smallest declared seed), every seed Dice labeled; cyan truth/orange prediction. |\n"
        "| image_shifts.pdf | image_shifts_source.csv | Exploratory native, letterbox and learned-grid descriptor relative shifts; median with Q25–Q75. Frozen definition, no refitting. |\n")
    return destination
