"""Reproducible raw-data inspection, reviewed grouping and split utilities."""

import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

MANIFEST_COLUMNS = ("image_id", "image_path", "mask_path", "class_label", "group_id", "split", "orig_h", "orig_w")
SPLIT_SEED = 20261203
SPLIT_RATIOS = {"train": .70, "val": .15, "test": .15}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha256(array):
    header = f"{array.shape}:{array.dtype}:".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def write_csv(path, rows, columns=None):
    path = Path(path)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    from src.data.release import write_release_text
    absolute = path.resolve()
    root = next((parent for parent in absolute.parents
                 if (parent / "data/metadata/freeze_v1.json").is_file()), absolute.parent)
    write_release_text(root, absolute, stream.getvalue())


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_pair(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if image is None or mask is None:
        raise ValueError(f"Unreadable pair: {image_path}, {mask_path}")
    if image.dtype != np.uint8 or mask.dtype != np.uint8:
        raise ValueError("Images and masks must be uint8 PNG data")
    if mask.ndim != 2 or mask.shape != image.shape:
        raise ValueError(f"Mask is not aligned with image: {mask_path}")
    values = set(np.unique(mask).tolist())
    if values not in ({0, 1}, {0, 255}, {1}, {255}):
        raise ValueError(f"Nonbinary or empty foreground mask: {mask_path}: {values}")
    return image, (mask > 0).astype(np.uint8) * 255


def _write_png_preserving_existing(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if current is None or not np.array_equal(current, array):
            raise FileExistsError(f"Refusing to overwrite different asset: {path}")
        return
    if not cv2.imwrite(str(path), array):
        raise OSError(f"Could not write {path}")


def canonicalize_pair(image_path, mask_path, output_image, output_mask):
    """Write a native-resolution grayscale image and a 0/255 mask."""
    image, mask = read_pair(image_path, mask_path)
    _write_png_preserving_existing(output_image, image)
    _write_png_preserving_existing(output_mask, mask)

def build_groups(image_ids, edges):
    """Connected components; stable group IDs independent of input ordering."""
    ids = sorted(image_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs")
    parent = {image_id: image_id for image_id in ids}

    def find(image_id):
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    for a, b in edges:
        if a not in parent or b not in parent:
            raise ValueError(f"Unknown group edge: {a}, {b}")
        root_a, root_b = find(a), find(b)
        parent[max(root_a, root_b)] = min(root_a, root_b)
    members = defaultdict(list)
    for image_id in ids:
        members[find(image_id)].append(image_id)
    groups = {}
    for component in members.values():
        group_id = "grp_" + hashlib.sha256("\n".join(component).encode()).hexdigest()[:12]
        groups.update({image_id: group_id for image_id in component})
    return groups


def assign_splits(rows, seed=SPLIT_SEED):
    """Stratified group assignment using class counts only, never image quality.

    Greedily minimize squared class-fraction errors, then move whole groups
    while this objective improves. A seeded tie order is stable across row order.
    """
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Rows must have unique IDs and must not be empty")
    labels = sorted({r["class_label"] for r in rows})
    if not set(labels).issubset({"benign", "malignant"}):
        raise ValueError("Unexpected class label")
    by_group = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["image_id"]):
        by_group[row["group_id"]].append(row)
    if len(by_group) < 3:
        raise ValueError("At least three groups are required for three splits")
    totals = Counter(r["class_label"] for r in rows)
    group_counts = {group: Counter(r["class_label"] for r in members) for group, members in by_group.items()}
    group_order = sorted(by_group)
    random.Random(seed).shuffle(group_order)
    group_order.sort(key=lambda group: -len(by_group[group]))
    counts = {name: Counter() for name in SPLIT_RATIOS}

    def score():
        return sum((counts[name][label] / totals[label] - fraction) ** 2
                   for name, fraction in SPLIT_RATIOS.items() for label in labels)

    assignment = {}
    for group in group_order:
        choices = []
        for name in SPLIT_RATIOS:
            counts[name].update(group_counts[group])
            choices.append((score(), name))
            counts[name].subtract(group_counts[group])
        best = min(choices, key=lambda item: (round(item[0], 14), list(SPLIT_RATIOS).index(item[1])))[1]
        assignment[group] = best
        counts[best].update(group_counts[group])
    improved = True
    while improved:
        improved = False
        for group in group_order:
            old = assignment[group]
            if sum(name == old for name in assignment.values()) <= 1:
                continue
            best, best_score = old, score()
            for name in SPLIT_RATIOS:
                if name == old:
                    continue
                counts[old].subtract(group_counts[group])
                counts[name].update(group_counts[group])
                new_score = score()
                counts[name].subtract(group_counts[group])
                counts[old].update(group_counts[group])
                if new_score < best_score - 1e-14:
                    best, best_score = name, new_score
            if best != old:
                counts[old].subtract(group_counts[group])
                counts[best].update(group_counts[group])
                assignment[group] = best
                improved = True
    if set(assignment.values()) != set(SPLIT_RATIOS):
        raise ValueError("Could not assign nonempty train/val/test groups")
    return {row["image_id"]: assignment[row["group_id"]] for row in rows}

def image_fingerprint(image):
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()[1:]
    phash = int("".join("1" if value else "0" for value in low > np.median(low)), 2)
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = int("".join("1" if value else "0" for value in (small[:, 1:] > small[:, :-1]).ravel()), 2)
    return phash, dhash


def scan_raw(root):
    root = Path(root)
    raw = root / "data/raw/zenodo_21128640/BUSI"
    images = sorted((raw / "images").glob("*.png"))
    masks = sorted((raw / "labels").glob("*.png"))
    if not images or {p.name for p in images} != {p.name for p in masks}:
        raise ValueError("Raw images and labels are missing or are not paired by filename")
    records = []
    for path in images:
        mask_path = raw / "labels" / path.name
        image, mask = read_pair(path, mask_path)
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        phash, dhash = image_fingerprint(image)
        mirror_phash, mirror_dhash = image_fingerprint(image[:, ::-1])
        records.append({
            "image_id": path.stem, "class_label": path.stem.split("_")[0],
            "source_image_path": path.relative_to(root).as_posix(),
            "source_mask_path": mask_path.relative_to(root).as_posix(),
            "orig_h": image.shape[0], "orig_w": image.shape[1],
            "image_file_sha256": file_sha256(path), "mask_file_sha256": file_sha256(mask_path),
            "gray_pixel_sha256": pixel_sha256(image), "mask_pixel_sha256": pixel_sha256(mask),
            "hflip_pixel_sha256": pixel_sha256(image[:, ::-1]),
            "foreground_fraction": float(np.count_nonzero(mask) / mask.size),
            "has_color_pixels": bool(np.any(rgb[..., 0] != rgb[..., 1]) or np.any(rgb[..., 1] != rgb[..., 2])),
            "phash": f"{phash:016x}", "dhash": f"{dhash:016x}",
            "hflip_phash": f"{mirror_phash:016x}", "hflip_dhash": f"{mirror_dhash:016x}",
        })
    return records


def candidate_pairs(root, records):
    """Hash-based candidates; decisions must be provided separately after review."""
    thumbnails = {}
    for record in records:
        image = cv2.imread(str(Path(root) / record["source_image_path"]), cv2.IMREAD_GRAYSCALE)
        thumbnails[record["image_id"]] = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    pairs = []
    for index, a in enumerate(records):
        for b in records[index + 1:]:
            direct_pd = (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count()
            direct_dd = (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count()
            mirror_pd = (int(a["phash"], 16) ^ int(b["hflip_phash"], 16)).bit_count()
            mirror_dd = (int(a["dhash"], 16) ^ int(b["hflip_dhash"], 16)).bit_count()
            exact = a["gray_pixel_sha256"] == b["gray_pixel_sha256"]
            exact_mirror = a["gray_pixel_sha256"] == b["hflip_pixel_sha256"]
            choices = [(direct_pd, direct_dd, "direct"), (mirror_pd, mirror_dd, "hflip")]
            eligible = [item for item in choices if item[0] <= 10 or item[1] <= 6]
            if not eligible and not (exact or exact_mirror):
                continue
            pd, dd, orientation = min(eligible, key=lambda item: (min(item[0] / 10, item[1] / 6), item[0] + item[1], item[2]))
            x, y = thumbnails[a["image_id"]], thumbnails[b["image_id"]]
            if orientation == "hflip":
                y = y[:, ::-1]
            mx, my = float(x.mean()), float(y.mean())
            vx, vy = float(x.var()), float(y.var())
            cov = float(((x - mx) * (y - my)).mean())
            similarity = ((2 * mx * my + 6.5025) * (2 * cov + 58.5225)
                          / ((mx * mx + my * my + 6.5025) * (vx + vy + 58.5225)))
            pairs.append({"image_a": a["image_id"], "image_b": b["image_id"],
                          "exact_gray_pixels": exact, "exact_hflip_pixels": exact_mirror,
                          "comparison": orientation, "phash_distance": pd, "dhash_distance": dd,
                          "global_ssim_128": round(similarity, 6)})
    return pairs

def validate_manifest(root, rows):
    if not rows or len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate IDs")
    group_splits = defaultdict(set)
    totals = Counter()
    for row in rows:
        if set(row) != set(MANIFEST_COLUMNS) or row["split"] not in SPLIT_RATIOS:
            raise ValueError("Manifest schema/split mismatch")
        if row["class_label"] not in ("benign", "malignant"):
            raise ValueError("Unexpected class label")
        group_splits[row["group_id"]].add(row["split"])
        image, mask = read_pair(Path(root) / row["image_path"], Path(root) / row["mask_path"])
        if image.shape != (int(row["orig_h"]), int(row["orig_w"])):
            raise ValueError(f"Incorrect native dimensions: {row['image_id']}")
        stored = cv2.imread(str(Path(root) / row["mask_path"]), cv2.IMREAD_UNCHANGED)
        if not set(np.unique(stored).tolist()).issubset({0, 255}):
            raise ValueError(f"Training mask must be stored as 0/255: {row['image_id']}")
        totals[(row["split"], row["class_label"])] += 1
    if any(len(names) != 1 for names in group_splits.values()):
        raise ValueError("Duplicate group leaks across splits")
    if {row["split"] for row in rows} != set(SPLIT_RATIOS):
        raise ValueError("Missing split")
    return {name: {label: totals[(name, label)] for label in ("benign", "malignant")}
            for name in SPLIT_RATIOS}
