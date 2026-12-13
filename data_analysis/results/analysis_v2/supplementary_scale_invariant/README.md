# Supplementary gain-invariant descriptors

**Auxiliary interpretation, not pre-registered metrics.** The proposal's contrast, speckle_proxy and boundary_sharpness remain the primary descriptors; features.py is unchanged.

**Note:** in this folder E3 is the original handoff setting (median 3×3 followed by CLAHE). The same metrics for the final validation-selected E3 (median 5×5) are in `../selected_e3_k5_20261210/`.

## Fixed spatial support and formulas

- Regions are built once per image from E0 and the original GT: non-overlapping 16×16 patches on a grid starting at the origin, outside the elliptical dilation ring of the original definition (radius max(3, round(0.02 × short side))); a patch must not touch the lesion or the ring, and at least 95% of its E0 pixels must be >5. All four arms share the same patches and the same valid pixels; patches are not re-selected from post-CLAHE brightness.
- For each patch the population SD / mean (ddof=0) is computed, then the median CV over all valid patches: **median_patch(SD_patch / mean_patch)**, not median(SD)/median(mean). Mean/SD diagnostic columns use original gray-level units; the ratio is dimensionless.
- The whole image is divided by 255, then the Sobel gradient magnitude (ksize=3, scale=1/8) is computed. The numerator is the mean magnitude on the one-pixel inner boundary of the original GT, identical to the primary boundary_sharpness. The denominator is **median_patch(mean_valid_pixels(|gradient|))**, the median over background patches of the mean gradient in each patch; the gradient is computed on the whole image first to avoid patch-border artefacts.
- edge_to_texture_ratio = numerator / denominator. Both are dimensionless, as is the ratio; higher values mean the boundary stands out more relative to background texture, which is not the same as segmentation or diagnostic performance.
- A denominator ≤0, no background or an empty GT gives NaN with a validity_note; no epsilon, clipping or imputation is used. All images are kept; paired summaries count only finite values and report n.

## Scope and outputs

- per_image_metrics.csv: all 615 × 4 image/arm rows. These are supplementary image descriptors, not model metrics. Columns include background CV, the ratio, boundary gradient, median background gradient, median patch mean/SD, fixed patch/pixel counts and validity notes.
- paired_changes.csv: per-image E1/E2/E3 − E0 absolute change and 100 × change / E0; the relative change is missing when the baseline is zero.
- paired_change_summary.csv: all/train/val/test × all/benign/malignant; n, mean, quantiles and counts of increases/decreases of the paired absolute/relative changes.
- component_change_summary.csv: all/all decomposition of per-image relative changes in the boundary gradient, background gradient, patch mean and SD.
- supplementary_paired_changes.png: paired relative changes for all images; dot = median, line = Q25–Q75 (not a CI); blue/orange/green = E1/E2/E3, dashed line = no change; original GT and fixed E0 background regions. Valid pair counts are in the CSVs.
- status.json: completeness counts and the agreement error between the numerator and the primary descriptor.

| arm | supplementary metric | median paired change (%) | Q25–Q75 (%) | images up / down |
| --- | --- | --- | --- | --- |
| E1 | background_cv | -6.6804 | [-8.3435, -5.2698] | 0 / 615 |
| E1 | edge_to_texture_ratio | +7.4012 | [+4.3047, +10.9481] | 587 / 28 |
| E2 | background_cv | +62.2330 | [+47.8079, +76.2581] | 615 / 0 |
| E2 | edge_to_texture_ratio | -23.6936 | [-32.7966, -15.2415] | 12 / 603 |
| E3 (3×3) | background_cv | +52.0462 | [+38.4510, +65.8102] | 615 / 0 |
| E3 (3×3) | edge_to_texture_ratio | -17.9145 | [-26.7823, -11.1945] | 24 / 591 |

The table is paired_change_summary.csv filtered to split=all, class_label=all. With a global positive multiplicative gain, fixed regions and no clipping or quantization, both ratios are unchanged; CV does not remove additive offsets, and CLAHE is a local non-linear mapping, so the ratios are not invariant to every intensity transform.
CV remains a proxy for background fluctuation and does not separate true speckle, anatomical texture, or text/ruler overlays. Because the E0 regions are fixed here, the change in this supplementary SD differs slightly from the primary speckle_proxy, which re-selects regions for each arm; that difference should not be attributed to the formula itself.

Reproduce from the project root: `python -m tools.run_scale_invariant_v2`. The fixed definitions were not chosen using test data; this analysis produces and interprets no model results.
