# Beyond Speckle — Data Curation and Statistical Analysis

COMS W4995-010 (Deep Learning for Computer Vision), Columbia University, Fall 2026.

**Lead and maintainer:** Yishan Song (ys4118).

**Collaborator:** Qingyu Yan (qy2338), model training and prediction outputs.

## Purpose

This module preserves the dataset audit, original feature definitions and statistical outputs
for the **first model experiment**. The [second training experiment and E4 supplement](../extended_experiments/README.md)
include their own preserved analysis code and five-seed results; use their reproduction entry points
for that version.

This module prepares and audits the dataset, measures how preprocessing changes ultrasound
images, and performs paired statistical analysis of saved segmentation predictions.
Yishan Song leads the data curation and analysis; Qingyu Yan collaborates through the
[model experiments and prediction outputs](../model/README.md).

Median filtering and CLAHE (contrast-limited adaptive histogram equalization) change the speckle,
texture and boundaries of breast-ultrasound images. *Beyond Speckle* asks **when** these
transformations help or hurt lesion segmentation. Four input pipelines are compared with an
identical compact U-Net, the same data split and three matched training seeds:

| Arm | Preprocessing (validation-selected) |
|---|---|
| E0 | raw grayscale image |
| E1 | median filter 3×3 |
| E2 | CLAHE, clip limit 2.0, 8×8 tiles |
| E3 | median filter 5×5, then CLAHE (clip 2.0, 8×8) |

The project is split by responsibility:

- **Data curation and statistical analysis (`data_analysis/`):** data download and audit, duplicate/near-duplicate content grouping,
  the fixed leakage-aware train/val/test split, the shared `preprocess()` function, original-image
  descriptors (lesion contrast, speckle/texture proxy, boundary sharpness), and all paired
  statistical analysis of the model results (paired ΔDice, content-group bootstrap CIs,
  benign/malignant strata, descriptor–ΔDice associations, rule-based cases, learning dynamics).
- **Model experiments (`../model/`, Qingyu):** data loader, augmentation, U-Net, training, validation-grid
  selection, evaluation and the native-resolution predictions. This analysis reads its outputs
  read-only (see *Inputs from the model project* below).

Headline result (92 held-out test images, 3 seeds): mean Dice E0 0.504, E1 0.495, E2 0.498,
E3 0.515. All three paired 95% CIs against raw input include zero. CLAHE gains are larger when the
original lesion contrast is low (Spearman ρ = −0.295, Holm-adjusted p = 0.039; exploratory).

## Functional layout

All paths below are relative to `data_analysis/`. Data, source code, results, tests,
notebooks and documentation are grouped by function.

```
data/
  manifest.csv                 single source of truth: 615 images, class, content group, split, size
  audit_log.csv                decision for each of the 629 source pairs (14 excluded, with reasons)
  processed/images, masks      615 native-resolution grayscale images and 0/255 binary masks
  metadata/                    source + checksums, grouping/review records, freeze manifest,
                               preprocessing reference hashes and reference PNGs
src/
  data/       audit.py (grouping, split, manifest validation), preprocess.py (E0–E3),
              verify.py (integrity check), release.py (freeze protection)
  analysis/   features.py (descriptors), statistics.py, cases.py, dataset_v2.py, figures_v2.py,
              scale_invariant_v2.py, selected_e3_k5.py, real_results_20261210.py, model_source.py
tools/        command-line entry points (see below) and figure helpers
tests/        unit tests for data contracts, preprocessing, statistics and the verifier
notebooks/    Yishan_Beyond_Speckle.ipynb — executed record of the download/audit/split pipeline
docs/         TRAINING_HANDOFF.md (data/preprocessing interface given to the model project),
              project proposal
results/      all analysis outputs (tables and figures), reproducible with the commands below
```

## Installation

Python 3.13 or 3.14 (64-bit). From the repository root:

```sh
cd data_analysis
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

This environment is separate from the model project's environment (which pins older NumPy/OpenCV
for PyTorch). Use one virtual environment per folder.

## Data

The processed data needed for every analysis (`data/processed/`, 615 pairs) is included, so no
download is required to reproduce the results.

Source: curated BUSI v1 (Ortiz de Murua, Inés Armas & Heras), Zenodo,
[doi:10.5281/zenodo.21128640](https://doi.org/10.5281/zenodo.21128640), license CC BY 4.0;
derived from BUSI (Al-Dhabyani et al., 2020, [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)).
Masks were binarized to 0/255 and images converted to grayscale; text and measurement overlays
were kept. The raw archive (`BUSI.zip`, MD5 `c6d336ffa4b0314b1488c7e4c686d7d8`) is not stored in
the repository; download URL and checksums are in `data/metadata/source.json`, and the audit that
produced `data/manifest.csv` from it is recorded step by step in
`notebooks/Yishan_Beyond_Speckle.ipynb`.

## How to run

All commands are run from this folder.

**1. Verify the data and preprocessing** (≈1 min)

```sh
python -m src.data.verify
python -m pytest -q
```

`verify` checks 1,251 frozen file checksums, the manifest, the split and the E0–E3 preprocessing
reference pixels. CLAHE output can differ by 1–2 gray levels across CPU platforms; E2/E3 references
are therefore matched within a fixed tolerance (≤2 gray levels, ≤1% of pixels), while E0/E1 must
match exactly.

**2. Model-independent image analysis** (≈2 min)

```sh
python -m tools.run_analysis_v2            # data description, descriptors, class comparison,
                                           # preprocessing effects on images -> results/analysis_v2/
python -m tools.run_scale_invariant_v2     # supplementary ratios -> results/analysis_v2/supplementary_scale_invariant/
```

**3. Analysis of the trained models**

These steps read the model project's outputs. Pass the model project's root folder (the folder that
contains `results/eval/per_image_metrics.csv` and `results/selection.json`), or a ZIP of it:

```sh
MODEL=../model                              # adjacent model project in this repository

python -m tools.run_selected_e3_k5 --model-results "$MODEL"
#   image descriptors for the validation-selected E3 (median 5×5) -> results/analysis_v2/selected_e3_k5_20261210/

python -m src.analysis.real_results_20261210 --model-results "$MODEL"
#   main table, paired ΔDice + bootstrap CIs, class strata, descriptor associations,
#   rule-based cases, learning dynamics -> results/analysis_v2/real_results_20261210/
```

Run the steps in this order: step 3 reads the tables written by step 2. No model is trained or
loaded here; every prediction mask is re-read and every Dice/IoU/precision/recall value is
recomputed from it and checked against the delivered metrics.

### Inputs from the model project

`results/eval/per_image_metrics.csv`, `results/eval/predictions/`, `results/selection.json`,
`results/runs/<run>/history.csv`, `results/analysis/*.csv` (used only for a cross-report consistency
check) and `src/data/preprocess.py` (must be identical to this folder's copy).

## Main outputs

| Path | Content |
|---|---|
| `results/analysis_v2/real_results_20261210/main_summary.csv`, `main_by_seed.csv` | Test Dice/IoU/precision/recall per arm, class and seed |
| `.../paired_effects.csv` | Paired differences vs. E0 (primary) and E3 vs. E1/E2 (secondary), 95% content-group bootstrap CIs |
| `.../feature_correlations.csv`, `feature_stratified_effects.csv` | Descriptor–ΔDice Spearman correlations (Holm-adjusted) and train-tertile strata |
| `.../selected_cases.csv`, `cases/` | Rule-selected improved / worsened / near-zero cases |
| `.../learning_runs.csv`, `learning_history.csv` | Training curves, best epochs, zero-validation epochs |
| `.../report_reconciliation.csv`, `report_consistency.csv` | Number-by-number agreement with the model project's results |
| `results/analysis_v2/selected_e3_k5_20261210/` | How each pipeline changes contrast, texture and boundary gradients (E3 = 5×5) |
| `results/analysis_v2/supplementary_scale_invariant/` | Background CV and edge-to-texture ratio (supplementary, not pre-registered) |
| `results/analysis_v2/*.csv, *.png` | Cohort description, original descriptors, benign vs. malignant comparison |
| `results/analysis/feature_bins_train.json` | Descriptor tertile cut points, fixed on training images before test evaluation |

## Methodological notes

- The split assigns whole content groups (exact and reviewed near-duplicates) to one subset;
  content groups are not verified patient IDs.
- Parameters were selected on validation data only (seed 0); test data was never used for selection.
- Seeds are averaged within each image before bootstrapping; bootstrap resamples content groups
  (5,000 draws, seed 20261203). Intervals are conditional on the trained models.
- Descriptor associations are exploratory and use the ground-truth mask; they are not causal.
- The original data handoff fixed E3 at median 3×3; the final E3 (5×5) came from the validation grid.
  Tables for the original 3×3 setting are kept in `results/analysis_v2/` as a supplement.
