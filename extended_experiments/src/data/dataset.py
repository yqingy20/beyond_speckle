"""Manifest-driven geometry; masks travel with images through every spatial transform."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from src.data.preprocess import preprocess


def geometry(h, w, side=256):
    scale = side / max(h, w)
    height, width = max(1, round(h * scale)), max(1, round(w * scale))
    return height, width, (side-height)//2, (side-width)//2


def letterbox(arr, geom, interpolation, side=256):
    h, w, top, left = geom
    canvas = np.zeros((side, side), arr.dtype)
    canvas[top:top+h, left:left+w] = cv2.resize(arr, (w, h), interpolation=interpolation)
    return canvas


def restore(probability, geom, original_shape):
    h, w, top, left = geom
    region = probability[top:top+h, left:left+w]
    return cv2.resize(region, original_shape[::-1], interpolation=cv2.INTER_LINEAR) >= 0.5


def augment(image, mask, rng):
    if rng.random() < 0.5:
        image, mask = cv2.flip(image, 1), cv2.flip(mask, 1)
    h, w = image.shape
    transform = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), rng.uniform(-8, 8), rng.uniform(.92, 1.08))
    image = cv2.warpAffine(image, transform, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(mask, transform, (w, h), flags=cv2.INTER_NEAREST)
    # Preserve zero-valued letterbox pixels under the gain transform.
    image = np.clip(image * np.float32(rng.uniform(.90, 1.10)), 0, 255)
    return image, mask


class Lesions(Dataset):
    """Cache deterministic inputs in RAM; derive each augmentation from seed, epoch and row."""
    def __init__(self, rows, arm, kernel, clip, seed, training=False, root=Path(".")):
        self.rows, self.seed, self.training, self.epoch = rows, seed, training, 0
        self.items, self.native = [], []
        for row in rows:
            image = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(root / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
            geom = geometry(*image.shape)
            image = preprocess(image, "E0" if arm == "E4" else arm, kernel, clip)
            self.items.append((letterbox(image, geom, cv2.INTER_AREA),
                               letterbox(mask, geom, cv2.INTER_NEAREST)))
            if not training:
                self.native.append((geom, mask > 0))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, mask = self.items[index]
        if self.training:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            image, mask = augment(image, mask, rng)
        return (torch.from_numpy(image.astype(np.float32) / 255).unsqueeze(0),
                torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0))
