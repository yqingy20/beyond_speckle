# E3 5×5: image analysis aligned with the final validation-selected setting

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

| metric | E1 median [Q25, Q75] % | E2 median [Q25, Q75] % | E3 k5 median [Q25, Q75] % |
| --- | --- | --- | --- |
| Lesion contrast | +0.9707 [+0.5275, +2.3808] | +0.8952 [-10.1200, +13.5899] | +5.7341 [-6.3272, +18.6210] |
| Background texture SD | -6.6239 [-8.1765, -5.3345] | +97.1346 [+88.0186, +109.1084] | +66.7110 [+59.1189, +74.4993] |
| Boundary gradient | -9.8598 [-12.7004, -5.9163] | +56.5461 [+35.4676, +76.9871] | +21.8739 [+9.1180, +33.4427] |
| Background CV | -6.6804 [-8.3435, -5.2698] | +62.2330 [+47.8079, +76.2581] | +36.5084 [+24.2821, +50.1177] |
| Edge-to-texture ratio | +7.4012 [+4.3047, +10.9481] | -23.6936 [-32.7966, -15.2415] | -7.8497 [-17.2687, +1.0113] |

Source: slide_plot_values.csv, identical to paired_change_summary.csv filtered to split=all, class_label=all; fields relative_pct_median, relative_pct_q25, relative_pct_q75.

## Direct comparison with the old E3 3×3

The denominator below is the old E3 3×3, **not E0**. Each entry summarises 615 pairs; see e3_k3_vs_k5_summary.csv
filtered to all/all, with per-image values in e3_k3_vs_k5_changes.csv. Subtracting two population medians relative
to E0 cannot replace these paired results.

| metric | E3 k5 vs old E3 k3 median change (%) | Q25–Q75 (%) |
| --- | --- | --- |
| Lesion contrast | +2.1179 | [+1.2525, +3.5944] |
| Background texture SD | -10.0091 | [-11.6860, -8.2667] |
| Boundary gradient | -13.8263 | [-17.9055, -8.6009] |
| Background CV | -9.6173 | [-11.3307, -8.3202] |
| Edge-to-texture ratio | +12.5779 | [+7.1813, +18.1944] |

## Metric definitions and interpretation

Compared image by image with the old E3 k3, k5 changes the background texture SD by -10.0091% and the boundary gradient by -13.8263%, showing that the larger median kernel smooths both the background and the boundary further. The supplementary edge-to-texture ratio changes by +12.5779% versus old k3 and by -7.8497% versus E0; background CV changes by +36.5084% versus E0. The final combination amplifies texture less, but this does not show that it "restores the original relative boundary" or "removes pure speckle noise". These numbers come from the all/all rows of the two summary tables above and are descriptive.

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
