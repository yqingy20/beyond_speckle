# Beyond Speckle — Extended Experiments

COMS W4995-010 · Deep Learning for Computer Vision · Columbia University · Fall 2026.

**Maintainer:** Yishan Song (ys4118). **Collaborator:** Qingyu Yan (qy2338), original U-Net, loader and model-experiment implementation.

This teacher-facing package contains the completed Windows / RTX 4070 extended experiments (the second training round):
validation-selected E0–E3 pipelines and the separately registered E4 learned-frontend supplement.
It is self-contained. The adjacent `model/` holds the first experiment.

## Start here

From `extended_experiments/`, use a separate 64-bit Python 3.12 environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m reproduction verify
python -m reproduction tests
```

Windows PowerShell: use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
The audit checks all retained file hashes, frozen assets, registrations, source snapshots,
40 checkpoints and all 7,400 native prediction masks against GT. It recomputes Dice, IoU,
precision and recall, without inference or training. Optional output: `--output replication/audit.json`
(the output file must be new).

## Layout

| Path | Purpose |
|---|---|
| `data/` | One frozen dataset: 615 native image/mask pairs, manifest, split and audit |
| `src/` | Main/E4 training, evaluation, current statistics, original feature definitions and figures |
| `features/` | Frozen original-image features, train cutpoints, E0 supplementary ratios and representative train IDs |
| `results_v2/` | 35 main models, predictions, training histories, selection locks, current analysis tables and PDF figures |
| `results_e4/` | 5 E4 models, predictions, frontend arrays, current tables/PDF figures and registered plan/lock |
| `protocol/` | Exact pre-E4 model source, recorded environments and necessary pilot/gate/deviation evidence |
| `reproduction/` | Verification, isolated analysis and fresh-output training entry points |
| `tests/` | Training, analysis and packaging checks |
| `notebooks/extended_experiments_reproduction.ipynb` | Executable factual audit and result tables |
| `MANIFEST_SHA256.json` | SHA256 inventory of retained package files |

Old handoff prompts, development/debug/cleanup logs, duplicate datasets, old personal notebooks
and first-experiment outputs are excluded. Critical failed-run and deviation evidence is retained
because it explains the recorded protocol. `protocol/data_reference.png` is a frozen data-verification
asset, rather than a current results figure.

## Recorded results

615 images: **430 train / 93 validation / 92 test**. Nine configurations × three selection
seeds produce 27 main runs; eight additional final-seed runs give 35 distinct models and
20 selected models. E4 adds five fixed-configuration models. Test means are image means
within seed, then means ± sample SD across five matched seeds; threshold 0.5.

| Arm | Selected input / fixed frontend | Test Dice, mean ± seed SD |
|---|---|---:|
| E0 | Raw grayscale | 0.7531 ± 0.0120 |
| E1 | Median 5×5 | 0.7476 ± 0.0085 |
| E2 | CLAHE clip2, tiles8×8 | 0.7427 ± 0.0056 |
| E3 | Median5×5 → CLAHE clip2, tiles8×8 | 0.7386 ± 0.0096 |
| E4 | Raw + learned residual frontend | 0.7513 ± 0.0061 |

Full precision: [primary summary](results_e4/analysis/primary_summary.csv),
[per-seed values](results_e4/analysis/by_seed.csv),
[paired intervals](results_e4/analysis/paired_intervals.csv).
E4−E0 mean ΔDice is −0.0017; two-way image × matched-seed bootstrap 95% CI
[−0.0125, 0.0103]. The interval includes zero.

Current feature associations, sensitivity analyses and rule-based cases:
[feature_analysis/](results_v2/feature_analysis/).

Open the [reproduction notebook](notebooks/extended_experiments_reproduction.ipynb) and Run All for saved-result
checks and tables.

## Recompute current tables and figures

```sh
python -m reproduction analyze --target main
python -m reproduction analyze --target e4
```

Each command uses a fresh workspace under ignored `replication/` and prints its location.
Main analysis uses the original feature definitions and train cutpoints. Legacy path aliases
are created only in the disposable workspace for the frozen implementation; they are not
extra datasets shipped in this package. Existing quantitative outputs are preserved.

To run the original strict data/preprocessing verifier in its expected layout:

```sh
python -m reproduction stage --variant e4 --destination replication/data-check
python -m src.data.verify --root replication/data-check/Qingyu
```

The original Windows strict CLAHE hashes differed from Mac by at most one gray level and
0.0717% changed pixels; the recorded bounded check used limits 2 levels / 1%. E0/E1 were exact.
[Recorded pixel comparison](protocol/preprocessing_check_windows.json).
The original strict references and preprocessing are retained, so a Windows strict hash failure
must still be distinguished from the bounded check. The saved-prediction audit is independent
of this platform-specific pixel issue.

## CUDA replay and fresh training

Recorded training used Windows, Python3.12.10, torch2.2.2+cu121, NumPy1.26.4,
OpenCV-headless4.11.0.86 and an RTX4070 Laptop GPU. Environment/package versions are in
[main environment](protocol/training_environment.json) and [E4 environment](protocol/e4/environment_e4.json).
Install the CUDA torch wheel before the remaining requirements:

```sh
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt pytest
python -m reproduction replay
```

Replay invokes the original 35+5 model verifiers. E4 retains exact recorded hardware, driver,
Python and package guards; the broad requirements alone do not guarantee that guard passes.
CPU verification does not claim to repeat CUDA forwards. [Fresh-output training commands](docs/REPRODUCING.md)
preserve source/recipe/seed settings and keep new runs separate from the archived experiment.

## Protocol and limitations

- The third main pilot strictly failed because seed1 epoch2 produced an empty validation
  prediction during warmup. Continuation was explicitly approved as a documented deviation.
  [Recipe](results_v2/RECIPE.md), [approval](results_v2/recipe_acceptance_deviation.json).
- Grid run `E3_k3_c3_s1` collapsed to background. Its actual best validation score remains zero;
  it was not removed or replaced.
- E4's initial five-epoch repeatability gate failed (max Dice difference0.0192 versus0.001).
  The original stop, amendment and approval remain visible.
  [Original stop record](results_e4/STOP.json), [approval](protocol/e4/reproduction_deviation_approval.json).
  Historical approval does not waive a new reproduction failure.
- Five seeds, one dataset and the same held-out cohort limit generalization. Intervals are
  conditional on the chosen recipe/configurations and do not include all selection uncertainty.

[Executed local checks and scope](docs/VALIDATION.md).

Data: curated BUSI v1 ([DOI](https://doi.org/10.5281/zenodo.21128640), CC BY4.0), derived from
original BUSI ([DOI](https://doi.org/10.1016/j.dib.2019.104863)). Acquisition metadata:
[data/metadata/source.json](data/metadata/source.json).
