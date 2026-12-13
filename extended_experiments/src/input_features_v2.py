"""Input-scale sensitivity using the single, frozen Yishan descriptor definition.

No correlations or new training cutpoints are fitted here. Native E0 values and
tertiles are read from frozen files. This module never loads a model/checkpoint.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.preprocess import preprocess

FEATURES = ("contrast", "speckle_proxy", "boundary_sharpness")


def load_frozen_features(yishan_root):
    path = Path(yishan_root) / "src/analysis/features.py"
    spec = importlib.util.spec_from_file_location("beyond_speckle_frozen_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _letterbox(image, mask, side=256):
    # Exactly the immutable dataset geometry and interpolation, without importing
    # its torch Dataset (the analysis has no inference dependency).
    scale = side / max(image.shape)
    h, w = [max(1, round(d * scale)) for d in image.shape]
    top, left = (side - h) // 2, (side - w) // 2
    image_box = np.zeros((side, side), dtype=np.uint8)
    mask_box = np.zeros((side, side), dtype=np.uint8)
    image_box[top:top + h, left:left + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    mask_box[top:top + h, left:left + w] = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return image_box, mask_box


def pool_grid(image, mask, stem):
    """Exact nonoverlapping average-pool intensity, nearest-neighbor mask.

    PyTorch avg_pool2d uses floor dimensions. The mask is resized only for this
    descriptor sensitivity analysis; the model target remains letterbox256.
    """
    if isinstance(stem, bool) or int(stem) != stem or stem < 1:
        raise ValueError("stem must be a positive integer")
    stem = int(stem)
    h, w = image.shape[0] // stem, image.shape[1] // stem
    if min(h, w) < 1:
        raise ValueError("Pooling stem exceeds image dimensions")
    image_blocks = image[:h * stem, :w * stem].astype(np.float64).reshape(h, stem, w, stem)
    pooled_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return image_blocks.mean((1, 3)), (pooled_mask > 0).astype(np.uint8) * 255


def compute_descriptors(manifest, configs, *, root, yishan_root, stem,
                        feature_module_root=None):
    """Return per-input features, shifts, summaries and explicit method metadata.

    Frozen descriptors require uint8. Average-pool outputs retain their exact
    float intensity diagnostics, then are rounded to nearest-even uint8 for that
    API; this approximation is recorded, bounded by 0.5/255 in normalized units.
    Feature units are normalized intensity per pixel of the stated scale.
    """
    root, yishan_root = Path(root), Path(yishan_root)
    module_root = Path(feature_module_root or yishan_root)
    source = module_root / "src/analysis/features.py"
    module = load_frozen_features(module_root)
    frozen_path = yishan_root / "results/analysis_v2/features_e0_e3.csv"
    bins_path = yishan_root / "results/analysis/feature_bins_train.json"
    frozen = pd.read_csv(frozen_path)
    if "arm" in frozen:
        frozen = frozen[frozen.arm == "E0"]
    if frozen.image_id.duplicated().any() or set(frozen.image_id) != set(manifest.image_id):
        raise ValueError("Frozen E0 features do not match the frozen manifest")
    bins = json.loads(bins_path.read_text())
    if set(FEATURES) - set(bins):
        raise ValueError("Frozen feature train cutpoints are incomplete")
    frozen = frozen.set_index("image_id")
    for column in ("split", "class_label", "group_id"):
        if column in frozen and not (manifest[column].to_numpy() ==
                                     frozen.loc[manifest.image_id, column].to_numpy()).all():
            raise ValueError(f"Frozen E0 metadata mismatch: {column}")
    configs = sorted(configs, key=lambda c: c["arm"])
    if {c["arm"] for c in configs} != {"E0", "E1", "E2", "E3"} or len(configs) != 4:
        raise ValueError("Descriptor analysis needs one locked configuration for E0–E3")
    stems = sorted({int(stem), 4})
    rows = []
    for item in manifest.to_dict("records"):
        image = cv2.imread(str(root / item["image_path"]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / item["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape != mask.shape:
            raise ValueError(f"Unreadable or mismatched image/mask: {item['image_id']}")
        for config in configs:
            arm = config["arm"]
            native = preprocess(image, arm, int(config["kernel"]), float(config["clip"]))
            box, mask_box = _letterbox(native, mask)
            scales = [("native", native, mask, 1), ("letterbox256", box, mask_box, 1)]
            scales.extend((f"learned_stem{s}", *pool_grid(box, mask_box, s), s) for s in stems)
            for scale, intensity, support, pooling in scales:
                quantized = np.rint(intensity).clip(0, 255).astype(np.uint8)
                values = module.compute_features(quantized, support)
                normalized = intensity.astype(np.float64) / 255
                lesion = (support > 0).astype(np.uint8)
                inner = cv2.erode(lesion, np.ones((3, 3), np.uint8),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
                boundary = (lesion > 0) & (inner == 0)
                gx = cv2.Sobel(normalized, cv2.CV_64F, 1, 0, ksize=3, scale=1 / 8)
                gy = cv2.Sobel(normalized, cv2.CV_64F, 0, 1, ksize=3, scale=1 / 8)
                if scale == "native" and arm == "E0":
                    # Keep frozen CSV values, including its missingness; never
                    # fit another native feature table or cutpoint definition.
                    for name in (*FEATURES, "validity_note", "ring_pixels", "background_patches"):
                        if name in frozen:
                            values[name] = frozen.loc[item["image_id"], name]
                rows.append(dict(image_id=item["image_id"], group_id=item["group_id"],
                                 class_label=item["class_label"], split=item["split"],
                                 arm=arm, kernel=config["kernel"], clip=config["clip"],
                                 scale=scale, stem=pooling, grid_h=intensity.shape[0],
                                 grid_w=intensity.shape[1],
                                 exact_input_mean=float(intensity.mean() / 255),
                                 requant_max_abs=float(np.abs(intensity - quantized).max() / 255),
                                 diagnostic_float_boundary_gradient=float(np.hypot(gx, gy)[boundary].mean())
                                 if boundary.any() else np.nan,
                                 **values))
    descriptors = pd.DataFrame(rows)
    baseline = descriptors[descriptors.arm == "E0"].set_index(["image_id", "scale"])
    shifts = []
    for row in descriptors[descriptors.arm != "E0"].to_dict("records"):
        for name in FEATURES:
            value, reference = row[name], baseline.loc[(row["image_id"], row["scale"]), name]
            valid = np.isfinite(value) and np.isfinite(reference)
            shifts.append({**{k: row[k] for k in ("image_id", "group_id", "class_label", "split",
                                                   "arm", "kernel", "clip", "scale", "stem")},
                           "feature": name, "value": value, "e0_value": reference,
                           "absolute_change": value - reference if valid else np.nan,
                           "relative_change": (value - reference) / reference
                           if valid and abs(reference) > 1e-12 else np.nan})
    shifts = pd.DataFrame(shifts)
    summary = []
    for keys, frame in shifts.groupby(["arm", "kernel", "clip", "scale", "stem", "feature"]):
        record = dict(zip(["arm", "kernel", "clip", "scale", "stem", "feature"], keys))
        record.update(analysis="exploratory_input_descriptors", n_images=len(frame))
        for column, prefix in [("relative_change", "relative"), ("absolute_change", "absolute")]:
            values = frame[column].dropna()
            q25, median, q75 = values.quantile([.25, .5, .75])
            record.update({f"{prefix}_n_valid": len(values), f"{prefix}_q25": q25,
                           f"{prefix}_median": median, f"{prefix}_q75": q75,
                           f"{prefix}_iqr": q75 - q25})
        summary.append(record)
    methods = dict(opencv_runtime=cv2.__version__, feature_source=str(source), feature_source_sha256=_sha(source),
                   frozen_e0_source=str(frozen_path), frozen_e0_sha256=_sha(frozen_path),
                   frozen_train_bins_source=str(bins_path), frozen_train_bins_sha256=_sha(bins_path),
                   train_bins=bins, descriptor_units="intensity/255; gradients per pixel at each stated scale",
                   pooled_intensity_rule="exact avg_pool intensity then nearest-even uint8 requantization for frozen API",
                   mask_rule="nearest-neighbor mask resize for descriptor sensitivity; model target unchanged at letterbox256",
                   direct_float_diagnostic="diagnostic_float_boundary_gradient uses exact pooled normalized intensities; excluded from frozen feature/correlation tables",
                   patch_rule="frozen 16x16 pixels at each scale; no retuning; missingness reported",
                   scales=["native", "letterbox256", *[f"learned_stem{s}" for s in stems]])
    return descriptors, shifts, pd.DataFrame(summary), methods
