"""Scientific figures and traceable notes for the isolated selected-E3 supplement."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from src.analysis.selected_e3_k5 import ALL_METRICS, selected_preprocess
from src.data.preprocess import ARMS
from tools.build_slides_figures_v2 import BG, INK, MUTED, ARM_COLORS, slide, save

TITLES = {'contrast': 'Lesion contrast', 'speckle_proxy': 'Background texture SD',
          'boundary_sharpness': 'Boundary gradient', 'background_cv': 'Background CV',
          'edge_to_texture_ratio': 'Edge-to-texture ratio'}
ARM_TITLES = ['E0 · original', 'E1 · median 3×3', 'E2 · CLAHE', 'E3* · median 5×5 + CLAHE']


def interval_panel(ax, rows, title, fontsize=17):
    rows = rows.sort_values('arm')
    low = min(0, rows.relative_pct_q25.min())
    high = max(0, rows.relative_pct_q75.max())
    span = max(high - low, 1)
    for y, row in zip([2, 1, 0], rows.itertuples()):
        color = ARM_COLORS[row.arm]
        ax.plot([row.relative_pct_q25, row.relative_pct_q75], [y, y], color=color,
                linewidth=7, alpha=.5, solid_capstyle='round')
        ax.plot(row.relative_pct_median, y, 'o', color=color, markersize=10)
        ax.text(high + .14 * span, y, f'{row.relative_pct_median:+.1f}%',
                fontsize=fontsize, weight='bold', va='center')
    ax.axvline(0, color='#8D999B', linewidth=1, linestyle='--', zorder=0)
    ax.set(yticks=[2, 1, 0], yticklabels=['E1', 'E2', 'E3*'], ylim=(-.6, 2.6),
           xlim=(low - .1 * span, high + .66 * span), xlabel='Paired change vs E0 (%)')
    ax.set_title(title, fontsize=fontsize + 2, pad=15)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.tick_params(axis='x', labelsize=14)
    ax.xaxis.label.set_size(14)


def image_quartet(fig, root, row, positions, title_size=15):
    image = cv2.imread(str(root / row.image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(root / row.mask_path), cv2.IMREAD_GRAYSCALE) > 0
    for arm, title, position in zip(ARMS, ARM_TITLES, positions):
        ax = fig.add_axes(position)
        ax.imshow(selected_preprocess(image, arm), cmap='gray', vmin=0, vmax=255,
                  interpolation='nearest')
        ax.contour(mask.astype(float), levels=[.5], colors=['#FFD43B'], linewidths=1.1)
        ax.set_title(title, fontsize=title_size, pad=10)
        ax.set_axis_off()


def number_table(frame):
    lines = ['| metric | E1 median [Q25, Q75] % | E2 median [Q25, Q75] % | E3 k5 median [Q25, Q75] % |',
             '| --- | --- | --- | --- |']
    for metric in ALL_METRICS:
        values = []
        for arm in ARMS[1:]:
            r = frame[(frame.metric == metric) & (frame.arm == arm)].iloc[0]
            values.append(f'{r.relative_pct_median:+.4f} [{r.relative_pct_q25:+.4f}, {r.relative_pct_q75:+.4f}]')
        lines.append('| ' + TITLES[metric] + ' | ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def write_notes(out, values, kernel, representatives):
    lines = ['| metric | E3 k5 vs old E3 k3 median change (%) | Q25–Q75 (%) |', '| --- | --- | --- |']
    for metric in ALL_METRICS:
        r = kernel[kernel.metric == metric].iloc[0]
        lines.append(f'| {TITLES[metric]} | {r.relative_pct_median:+.4f} | [{r.relative_pct_q25:+.4f}, {r.relative_pct_q75:+.4f}] |')
    comparison = '\n'.join(lines)
    k = kernel.set_index('metric')
    e3 = values[values.arm == 'E3'].set_index('metric')
    interpretation = (
        f"Compared image by image with the old E3 k3, k5 changes the background texture SD by "
        f"{k.at['speckle_proxy', 'relative_pct_median']:+.4f}% and the boundary gradient by "
        f"{k.at['boundary_sharpness', 'relative_pct_median']:+.4f}%, showing that the larger median kernel smooths "
        f"both the background and the boundary further. The supplementary edge-to-texture ratio changes by "
        f"{k.at['edge_to_texture_ratio', 'relative_pct_median']:+.4f}% versus old k3 and by "
        f"{e3.at['edge_to_texture_ratio', 'relative_pct_median']:+.4f}% versus E0; "
        f"background CV changes by {e3.at['background_cv', 'relative_pct_median']:+.4f}% versus E0. "
        'The final combination amplifies texture less, but this does not show that it "restores the original '
        'relative boundary" or "removes pure speckle noise". These numbers come from the all/all rows of the two '
        'summary tables above and are descriptive.'
    )
    readme = f'''# E3 5×5: image analysis aligned with the final validation-selected setting

This folder contains the **image-level analysis for E3 with a 5×5 median filter**. No model is trained here
and no conclusion about model performance is drawn; model results are analysed in
`../real_results_20261210/`.

## Setting and scope

- Frozen cohort: 615 images; original GT, native resolution, split, data and the default parameters of the shared code are unchanged.
- E0 = original, E1 = median 3×3, E2 = CLAHE clip 2, grid 8×8, E3* = median 5×5 followed by CLAHE clip 2, grid 8×8.
- Only E3 is recomputed; E0/E1/E2 are reused from the verified CSVs. The original E3 3×3 tables and figures are kept.
- The parameters come from the model project's results/selection.json. The seed-0 validation scores of the candidates were checked to match the three selected E3 runs; no parameter was chosen using test data. Configurations and validation scores are in selected_configuration.csv; source checksums are in provenance.json.
- This analysis aligns with a setting chosen after validation selection; it is not a pre-registered confirmatory experiment. The three primary descriptors reuse features.py unchanged; the two ratios remain labelled SUPPLEMENTARY / not pre-registered.

## Per-image change relative to E0

Each entry summarises 615 pairs. The relative change 100×(processed−E0)/E0 is computed for each image, then the
median and Q25–Q75 are reported; this is not a ratio of two population medians. The IQR describes spread across
images and is not a confidence interval. Whole-cohort values are descriptive; the full results stratified by
train/val/test and benign/malignant are in paired_change_summary.csv.

{number_table(values)}

Source: slide_plot_values.csv, identical to paired_change_summary.csv filtered to split=all, class_label=all; fields relative_pct_median, relative_pct_q25, relative_pct_q75.

## Direct comparison with the old E3 3×3

The denominator below is the old E3 3×3, **not E0**. Each entry summarises 615 pairs; see e3_k3_vs_k5_summary.csv
filtered to all/all, with per-image values in e3_k3_vs_k5_changes.csv. Subtracting two population medians relative
to E0 cannot replace these paired results.

{comparison}

## Metric definitions and interpretation

{interpretation}

Primary descriptor definitions are unchanged: contrast = |lesion mean − surrounding ring mean| / ring SD; speckle_proxy = median SD of eligible 16×16 background patches; boundary_sharpness = mean Sobel gradient on the inner boundary of the original GT. Regions and eligibility rules come entirely from features.py and are applied to each processed image; the background support of the primary descriptors can therefore change with the threshold and is not fixed.

Supplementary definitions are unchanged: background CV = median over fixed background patches of SD/mean; edge-to-texture ratio = mean gradient on the original GT boundary / median mean gradient of the background patches. The supplementary background regions are defined once from E0 and the original GT and shared by all arms; see ../supplementary_scale_invariant/README.md.

The ratios are invariant to a global positive multiplicative gain without clipping or requantization; they do not remove CLAHE's local non-linearity, and CV does not remove additive offsets. These are proxies for texture and boundaries and cannot by themselves demonstrate speckle removal, diagnostic value or model performance.

## Output index

- primary_features_e0_e3_selected.csv / supplementary_features_e0_e3_selected.csv: 2460 rows each, per-image descriptors for all four arms; E3 is k5.
- primary_paired_changes_vs_e0.csv / supplementary_paired_changes_vs_e0.csv: 1845 rows each, absolute/relative per-image change versus E0.
- paired_change_summary.csv: 180 rows, 12 split×class strata, 3 treatment arms, 5 metrics.
- e3_k3_vs_k5_changes.csv / e3_k3_vs_k5_summary.csv: 615-row per-image comparison / 60-row stratified summary.
- supplementary_component_change_summary.csv: changes in the numerator and denominator of the supplementary ratios.
- pixel_computation_checks.csv: per-image checks of dtype, size, median5→CLAHE order and agreement of the primary/supplementary boundary numerator.
- 01_primary_feature_shifts_selected_e3.png: medians/IQR of the primary descriptors plus a four-panel train example.
- 02_supplementary_shifts_selected_e3.png: the two supplementary metrics, marked as not pre-registered.
- 03_train_low_selected_e3.png / 04_train_medium_selected_e3.png / 05_train_high_selected_e3.png: the three original train examples, each as an E0–E3* panel with the original GT in yellow and a shared grayscale range [0,255]. No new images were selected.
- CAPTIONS.md: a speaking point and caption for each figure.

## Reproduce

From the project root:

```sh
python -m tools.run_selected_e3_k5 --model-results <model project folder or ZIP>
```

To redraw only the figures and notes in this folder: `python -m tools.selected_e3_k5_figures`.
'''
    (out / 'README.md').write_text(readme)
    captions = '''# E3 k5 figure captions and speaking points

Common setting: 1920×1080, 16:9; 615 frozen images. E0 original, E1 median 3×3, E2 CLAHE clip 2/grid 8×8, E3* median 5×5 followed by the same CLAHE. All percentages are per-image changes relative to E0; dots = medians, lines = Q25–Q75, not confidence intervals. Axis ranges differ by metric; the legend lists each processing setting.

## 01_primary_feature_shifts_selected_e3.png

Speaking point: We keep the original three descriptor definitions and only align the E3 image analysis with the finally selected 5×5 setting.

Caption: Top row, median and IQR of the per-image relative change in lesion contrast, background texture SD and GT boundary gradient, 615 pairs each. Bottom row, the train medium example malignant_146 with fixed grayscale [0,255]; yellow is the unprocessed original GT contour, and no processed image changes geometry. Full values are in the primary rows of slide_plot_values.csv.

## 02_supplementary_shifts_selected_e3.png

Speaking point: These two supplementary ratios help separate texture amplification from relative boundary preservation; they do not indicate model performance.

Caption: Left, edge-to-texture ratio; right, background CV. Background regions are fixed from E0; 615 pairs, median/IQR. SUPPLEMENTARY / not pre-registered, an auxiliary interpretation that does not replace the primary descriptors. Full values are in the supplementary_not_preregistered rows of slide_plot_values.csv; formulas are in README.md.
'''
    for i, row in enumerate(representatives.itertuples(), 3):
        captions += f'''
## {i:02d}_train_{row.contrast_bin}_selected_e3.png

Speaking point: The original train {row.contrast_bin}-contrast example shown for E0–E3; the last column uses the 5×5 setting.

Caption: {row.image_id}, {row.class_label}, train; E0 contrast={row.contrast:.6f}. Images at native resolution, displayed with the original aspect ratio and fixed grayscale [0,255]; yellow is the original GT. Masks are unprocessed and the selection rule is unchanged: train E0 contrast is split into tertiles, and within each tertile the image closest to the tertile median is chosen (ties broken by image_id), with three distinct content groups. Full selection details: representative_train_images.csv (copied byte for byte from the original analysis folder).
'''
    (out / 'CAPTIONS.md').write_text(captions)


def build(root, output=None):
    root = Path(root).resolve()
    out = Path(output) if output is not None else root / 'results/analysis_v2/selected_e3_k5_20261210'
    try:
        font_manager.findfont('Avenir Next', fallback_to_default=False)
        font = 'Avenir Next'
    except ValueError:
        font = 'DejaVu Sans'
    plt.rcParams.update({'font.family': font, 'font.size': 16, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.facecolor': BG})
    values = pd.read_csv(out / 'slide_plot_values.csv')
    if len(values) != 15 or not values.relative_pct_n_valid.eq(615).all():
        raise ValueError('Expected 15 complete all-cohort paired summaries')
    representative_path = root / 'results/analysis_v2/representative_train_images.csv'
    representatives = pd.read_csv(representative_path)
    if len(representatives) != 3 or not representatives.split.eq('train').all():
        raise ValueError('Expected the three existing train representatives')
    (out / representative_path.name).write_bytes(representative_path.read_bytes())
    fig = slide('Image feature shifts with the selected 5×5 E3 setting.')
    fig.text(.06, .807, 'E3* is validation-selected; original feature definitions are retained.', fontsize=17, color=MUTED)
    for j, metric in enumerate(ALL_METRICS[:3]):
        ax = fig.add_axes([.10 + j * .302, .51, .245, .235])
        interval_panel(ax, values[values.metric == metric], TITLES[metric], 16)
    row = representatives[representatives.contrast_bin == 'medium'].iloc[0]
    image_quartet(fig, root, row, [[.10 + j * .215, .13, .185, .245] for j in range(4)], 14)
    fig.text(.06, .078, 'Dots = medians; lines = IQR · 615 pairs · example: train / malignant_146 · yellow = original GT', fontsize=14, color=MUTED)
    fig.text(.06, .035, 'E1 median 3×3 · E2 CLAHE · E3* median 5×5 then CLAHE · all changes vs E0 · fixed display [0,255]', fontsize=14, color=MUTED)
    save(fig, out, '01_primary_feature_shifts_selected_e3.png')
    fig = slide('Relative texture and edge effects with the selected E3.')
    fig.text(.94, .95, 'SUPPLEMENTARY / not pre-registered', ha='right', va='top', fontsize=15, color='#9B5C23', weight='bold')
    for j, metric in enumerate(['edge_to_texture_ratio', 'background_cv']):
        interval_panel(fig.add_axes([.13 + j * .455, .26, .335, .43]), values[values.metric == metric], TITLES[metric], 21)
    fig.text(.06, .16, 'Dots = medians; lines = IQR · 615 pairs · fixed E0 background regions', fontsize=17, color=MUTED)
    fig.text(.06, .098, 'E1 median 3×3 · E2 CLAHE · E3* median 5×5 then CLAHE · all changes vs E0', fontsize=16, color=MUTED)
    fig.text(.06, .042, 'Auxiliary interpretation, not model performance · two axes have different ranges', fontsize=14, color=MUTED)
    save(fig, out, '02_supplementary_shifts_selected_e3.png')
    for i, row in enumerate(representatives.itertuples(), 3):
        fig = slide(f'Train example · {row.contrast_bin} original lesion contrast')
        fig.text(.06, .79, f'{row.image_id} · {row.class_label} · original contrast {row.contrast:.3f} · same example as the 3×3 analysis', fontsize=18, color=MUTED)
        image_quartet(fig, root, row, [[.055 + j * .232, .19, .202, .50] for j in range(4)], 16)
        fig.text(.06, .12, 'Yellow = original GT · shared grayscale [0,255] · native geometry · E3* uses median 5×5 before CLAHE', fontsize=16, color=MUTED)
        fig.text(.06, .05, 'Selected from train E0 contrast tertiles; closest to each within-tertile median · no new case selection', fontsize=14, color=MUTED)
        save(fig, out, f'{i:02d}_train_{row.contrast_bin}_selected_e3.png')
    kernel = pd.read_csv(out / 'e3_k3_vs_k5_summary.csv')
    write_notes(out, values, kernel[(kernel.split == 'all') & (kernel.class_label == 'all')], representatives)
    print('Created five selected-E3 figures and traceable notes', flush=True)


if __name__ == '__main__':
    build(Path.cwd())
