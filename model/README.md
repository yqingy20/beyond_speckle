# Beyond Speckle — U-Net training and native-resolution evaluation

COMS W4995-010 (Deep Learning for Computer Vision), Columbia University, Fall 2026.  
Author of this part: **Qingyu Yan (qy2338)**. Teammate: Yishan Song (ys4118).

## Project overview

This directory preserves the **first CPU experiment**. The [second training experiment and E4 supplement](../extended_experiments/README.md) are maintained separately.

Does preprocessing a breast ultrasound image improve the predicted lesion mask? We trained a compact U-Net under four input conditions, using a fixed split of 430 training, 93 validation and 92 test scans. Each condition used the same architecture, augmentation, optimizer and three matched training seeds.

| Arm | Validation-selected input | Mean test Dice |
|---|---|---:|
| E0 | Raw grayscale image | 0.5044 |
| E1 | 3 × 3 median filter | 0.4952 |
| E2 | CLAHE with clip limit 2.0 and an 8 × 8 tile grid | 0.4982 |
| E3 | 5 × 5 median filter followed by the same CLAHE | 0.5148 |

E3 had the highest mean Dice. Its paired difference from E0 was +0.0103 (95% bootstrap interval −0.0064 to +0.0290). All three intervals against E0 included zero.

- **This folder (Qingyu):** image loading and paired augmentation, U-Net implementation, training, validation-based configuration and checkpoint selection, native-resolution predictions, metrics and verification.
- **[Data curation and statistical analysis](../data_analysis/README.md):** data audit, frozen split, shared preprocessing, image descriptors and paired statistical analysis.

## Repository layout

| Path | Contents |
|---|---|
| `data/manifest.csv`, `data/processed/` | Fixed split and 615 native-resolution image–mask pairs |
| `src/data/dataset.py` | Aspect-preserving resize, padding, paired augmentation and inverse geometry |
| `src/model.py`, `src/experiment.py` | U-Net, loss, training, validation selection and inference |
| `results/runs/`, `results/selection.json` | Training histories, weights, candidate settings and selected checkpoints |
| `results/eval/` | Native-resolution binary predictions and per-image Dice, IoU, precision and recall |
| `src/verify_results.py` | Independent metric recomputation and checkpoint replay |

## Installation

From the repository root, enter the model directory and create a Python 3.12 environment. Run the remaining model commands from this directory.

```sh
cd model
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The archived CPU runs used PyTorch 2.2.2, NumPy 1.26.4 and OpenCV 5.0.0. The installation requirements use OpenCV 4.11.0.86, which also passed the frozen preprocessing checks and checkpoint replay.

## How to run

**1. Verify the archived experiment.** The data and predictions are included in this folder.

```sh
python -m src.data.verify
python -m src.verify_results --replay
```

The verifier recomputes all four metrics for 2,220 validation and test masks and reruns one test image through each of the 12 selected checkpoints.

**2. Train and evaluate all four conditions from scratch.**

```sh
python -m src.check
python -m src.experiment --device cpu --output replication
python -m src.verify_results --output replication --replay
python -m src.analysis --output replication
```

The first command checks geometric alignment and fits ten training images. The experiment compares nine preprocessing candidates at seed 0, then trains seeds 1 and 2 for the winner in each arm. This yields 17 distinct runs and 12 selected checkpoints. Each run uses AdamW, batch size 16, a 10-epoch limit and early stopping after four epochs without improvement. Test evaluation begins after all selections are fixed. Use a fresh output directory when changing the protocol.

## Main outputs

[Per-image metrics](results/eval/per_image_metrics.csv) identify each image, split, arm, seed and prediction path. [Selection records](results/selection.json) link each configuration to its checkpoint.

The [selected-pipeline analysis](../data_analysis/results/analysis_v2/real_results_20261210/) uses the same predictions and the data-analysis component’s definition of lesion contrast.

## Data and attribution

The project uses the [curated BUSI v1 release](https://doi.org/10.5281/zenodo.21128640) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), derived from the [original BUSI collection](https://doi.org/10.1016/j.dib.2019.104863). The architecture adapts [U-Net](https://arxiv.org/abs/1505.04597).
