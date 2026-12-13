# Beyond Speckle training handoff v1 — 2026-12-03

Source: Zenodo curated BUSI v1, https://zenodo.org/records/21128640, DOI 10.5281/zenodo.21128640.
License: CC BY 4.0. Creators: Joaquín Ortiz de Murua, Adrián Inés Armas, Jónathan Heras; original BUSI: Al-Dhabyani et al. (2020).

## Release

- Raw source: 629 pairs. Primary release: 615 pairs / 484 content groups.
- 14 images in 6 cross-class content groups excluded before splitting; raw files retained by Yishan.
- Content groups come from reviewed exact/near-image matches, not verified patient IDs.
- Seed for split: 20261203. All E0–E3 runs use this exact manifest.

| split | benign | malignant | total |
|---|---:|---:|---:|
| train | 288 | 142 | 430 |
| val | 62 | 31 | 93 |
| test | 62 | 30 | 92 |

## Quick start

1. Extract this ZIP into a new folder, then open a terminal in that folder.
2. Use the recorded NumPy/OpenCV versions, or verify pixel references before accepting another environment.
3. Run: python -m src.data.verify
4. Read data/manifest.csv. Paths are relative to this folder. Do not split again.
5. Start integration using data/metadata/smoke_train.csv (5 benign + 5 malignant train images from distinct groups).

## Image and mask contract

- image_path points to an original-resolution, uint8 grayscale PNG; it matches cv2.IMREAD_GRAYSCALE of the raw source.
- mask_path points to an original-resolution, uint8 0/255 binary PNG. Read masks as (mask > 0).astype(float32).
- Original labels were 0/1; canonical masks are copies in a new directory.
- Call src.data.preprocess.preprocess(image_u8, arm) before any resize or padding.
- E0 identity; E1 median 3x3; E2 CLAHE clipLimit=2.0, tileGridSize=(8,8); E3 median then CLAHE.
- The function does not resize, normalize, augment, mutate the input, or process masks.
- DataLoader/training owner Qingyu handles aspect-preserving resize/padding to 256x256, paired train-only augmentations, tensors and original-size prediction restoration.
- Geometry requires nearest-neighbor masks. Restore probabilities by unpadding and bilinear resizing, then threshold at 0.5.
- Before formal runs, Qingyu must independently check geometric alignment/restoration and small-sample overfit.

## Example

    import cv2, numpy as np
    from src.data.preprocess import preprocess
    image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
    model_input = preprocess(image, arm="E3")  # still uint8 HxW
    binary_mask = (mask > 0).astype(np.float32)
    # apply Qingyu's paired geometry next, then image / 255

## Results to return

results/eval/per_image_metrics.csv:
image_id,group_id,class_label,split,arm,seed,run_id,dice,iou,precision,recall,pred_path

Metrics are per-image, at original resolution, in [0,1]. pred_path is a project-relative path to a 0/255 PNG at original dimensions.
Expected formal seeds are 0/1/2 for every arm. Use validation for selection; evaluate test after configurations and checkpoints are fixed.

## Integrity and audit

data/metadata/freeze_v1.json lists SHA-256 for all shipped assets and interfaces.
data/audit_log.csv records all inclusion/exclusion decisions.
data/metadata/near_duplicate_review.csv records 161 reviewed candidate edges, with conservative grouping of uncertain similar views.
Overlays/calipers/text remain in all arms; no inpainting or cropping was introduced.
Automated structural checks covered every source pair; visual review covered candidates, color flags and area extremes, not an expert clinical re-annotation.
