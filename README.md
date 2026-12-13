# Beyond Speckle

COMS W4995-010 (Deep Learning for Computer Vision), Columbia University, Fall 2026.

A controlled study of input preprocessing for breast-lesion segmentation on curated BUSI
ultrasound images. Qingyu Yan developed the original model, data loader and model-experiment
implementation. Yishan Song maintains data curation, image-feature and paired statistical
analysis, and the second-experiment reproduction module. Component READMEs describe ownership
and collaboration.

## Components and experiment versions

| Component | Function and instructions |
|---|---|
| `data_analysis/` | [Data curation and statistical analysis](data_analysis/README.md): frozen split, audit, original descriptors and first-experiment statistical outputs |
| `model/` | [First model experiment](model/README.md): original compact CPU U-Net, three-seed training, checkpoints and native predictions |
| `extended_experiments/` | [Extended experiments and E4 supplement](extended_experiments/README.md): Windows/RTX4070 retraining, five-seed results, exact source versions and self-contained reproduction code |

```text
data_analysis/         dataset audit, image descriptors and first-experiment analysis
model/                 first CPU model experiment and archived predictions
extended_experiments/  extended segmentation experiments and fixed E4 supplement
  src/             delivered main/E4 scientific implementations
  results_v2/      main validation grid, selected checkpoints, predictions and analyses
  results_e4/      E4 fixed-configuration runs, frontend analyses and protocol records
  reproduction/   audits, isolated recomputation and fresh-output training entry points
  notebooks/      executed factual reproduction notebook
  features/        original descriptors, train cutpoints and supplementary inputs
  protocol/        source snapshot, environments and essential experiment evidence
```

The frozen cohort is the same **615 images: 430 training, 93 validation and 92 test**. Keep versioned
results separate: the experiments differ in learned resolution, model width, learning rate,
training budget and validation-selection protocol. Comparisons between versions are descriptive.

## Latest recorded results: extended experiments

The main study uses a stem 1 / width 16 U-Net and nine configurations × three selection seeds,
then two additional seeds for each selected pipeline: 35 distinct main models and 20 selected
models. E4 adds five fixed-configuration learned-frontend models without a grid. The following
scores are means of image-level test scores within each seed, then means ± sample SD across
**five matched seeds and 92 test images**.

| Arm | Selected input / fixed frontend | Test Dice, mean ± seed SD |
|---|---|---:|
| E0 | Raw grayscale | 0.7531 ± 0.0120 |
| E1 | Median 5×5 | 0.7476 ± 0.0085 |
| E2 | CLAHE clip2, tiles8×8 | 0.7427 ± 0.0056 |
| E3 | Median5×5 → CLAHE clip2, tiles8×8 | 0.7386 ± 0.0096 |
| E4 | Learned residual frontend + raw input | 0.7513 ± 0.0061 |

Full precision: [main primary summary](extended_experiments/results_v2/analysis/primary_summary.csv),
[E4-inclusive primary summary](extended_experiments/results_e4/analysis/primary_summary.csv) and
[per-seed results](extended_experiments/results_e4/analysis/by_seed.csv).
E4−E0 mean ΔDice is −0.0017, with two-way image × paired-seed bootstrap 95% CI [−0.0125,0.0103].
The interval includes zero. [All paired effects and interval methods](extended_experiments/results_e4/analysis/paired_intervals.csv).

[Executed reproduction notebook](extended_experiments/notebooks/extended_experiments_reproduction.ipynb).

The third main pilot did not strictly pass every prespecified criterion; its continuation was
explicitly approved as a documented deviation. E4's original five-epoch repeatability gate
also failed and has its own preserved approval/amendment. Failed runs and original stop records
remain included. [Recipe/deviation](extended_experiments/results_v2/RECIPE.md),
[E4 deviation](extended_experiments/protocol/e4/reproduction_deviation_approval.json).
These records are retained as deviations, not reclassified as strict passes.

## Reproduce the extended experiments

Use a separate 64-bit Python3.12 environment. Start at the repository root:

```sh
cd extended_experiments
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m reproduction verify
python -m pytest -q
python -m reproduction tests
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1`. For CUDA replay or retraining,
install the pinned CUDA wheel first and follow [the recorded environment instructions](extended_experiments/README.md#cuda-replay-and-fresh-training).
The CPU audit checks file/source hashes, registrations, checkpoints and all 7,400 saved native
prediction masks against GT; it does not train or execute a network. The test command runs the consolidated training, analysis and reproduction-helper suite. [Local verification and scope](extended_experiments/docs/VALIDATION.md).

From `extended_experiments/`, recompute saved-prediction tables and figures in fresh copies:

```sh
python -m reproduction analyze --target main
python -m reproduction analyze --target e4
```

Recorded-device replay is `python -m reproduction replay` and requires CUDA and the recorded E4
environment. Exact fresh-output grid/final/eval and E4 training commands are in
[REPRODUCING.md](extended_experiments/docs/REPRODUCING.md). Existing outputs, source snapshots, locks and approvals
are not overwritten. The package restores historical workspace paths only inside `replication/`
so the original protected-path and source-hash guards continue to work.

## First experiment archive

`model/` retains the original three-seed, 10-epoch CPU experiment. Its mean test Dice is 0.5044
for raw input, 0.4952 for median filtering, 0.4982 for CLAHE and 0.5148 for median followed by CLAHE;
each original paired 95% interval versus raw input includes zero. These numbers describe the
first experiment, not the latest five-seed study.

[First-experiment metrics](model/results/eval/per_image_metrics.csv),
[selection records](model/results/selection.json) and
[selected-pipeline statistical analysis](data_analysis/results/analysis_v2/real_results_20261210/).
The earlier model-side analysis uses a different contrast descriptor; the linked statistical
analysis uses the original data-analysis definitions.

To verify the first saved model experiment from the repository root:

```sh
cd model
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.verify
python -m src.verify_results --replay
```

To reproduce its data/feature analysis, start separately at the repository root:

```sh
cd data_analysis
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.verify
python -m tools.run_analysis_v2
python -m tools.run_scale_invariant_v2
python -m tools.run_selected_e3_k5 --model-results ../model
python -m src.analysis.real_results_20261210 --model-results ../model
```

Each component uses its own working directory and environment. The original model and data
projects both import a local package named `src`; do not import both into one long-lived Python
process. For the second experiment, use the extended_experiments entry points rather than directing the
first-experiment adapter at a different result schema.

## Data and provenance

The data derive from [curated BUSI v1](https://doi.org/10.5281/zenodo.21128640) (CC BY 4.0) and
the [original BUSI collection](https://doi.org/10.1016/j.dib.2019.104863). Dataset acquisition,
content-group split, exclusions and preprocessing records accompany each delivered component.
`extended_experiments/` contains one dataset, current main/E4 code, checkpoints, predictions and necessary protocol
evidence. The package contains the files needed to reproduce the recorded experiments.
[Retained-file SHA256 inventory](extended_experiments/MANIFEST_SHA256.json),
[data source metadata](extended_experiments/data/metadata/source.json).
