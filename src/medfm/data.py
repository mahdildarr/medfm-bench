"""MedMNIST+ datasets and label-efficient subsets.

MedMNIST v2/v3 ships every 2D dataset at 28, 64, 128 and 224 px. We use the
224 px version so that backbones see inputs at their native resolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Four modalities, chosen to span the distance from natural images:
#   chest X-ray (grayscale, radiology), breast ultrasound (grayscale, speckle),
#   blood cell microscopy (RGB), abdominal CT (grayscale, axial slices)
DEFAULT_DATASETS = ["pneumoniamnist", "breastmnist", "bloodmnist", "organamnist"]


@dataclass
class Split:
    images: np.ndarray  # (n, H, W) or (n, H, W, 3), uint8
    labels: np.ndarray  # (n,), int


@dataclass
class TaskData:
    name: str
    class_names: list[str]
    modality: str
    train: Split
    val: Split
    test: Split

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def load_medmnist(name: str, size: int = 224, root: str = "data") -> TaskData:
    import os

    import medmnist
    from medmnist import INFO

    info = INFO[name]
    if info["task"] not in ("binary-class", "multi-class"):
        raise ValueError(f"{name}: only single-label tasks are supported (got {info['task']})")
    cls = getattr(medmnist, info["python_class"])
    os.makedirs(root, exist_ok=True)
    splits = {}
    for split in ("train", "val", "test"):
        ds = cls(split=split, download=True, size=size, root=root)
        splits[split] = Split(images=ds.imgs, labels=ds.labels.reshape(-1).astype(int))
    labels = info["label"]
    class_names = [labels[str(i)] for i in range(len(labels))]
    return TaskData(name, class_names, info["description"].split(".")[0], **splits)


def stratified_subset(labels: np.ndarray, fraction: float, seed: int, min_per_class: int = 2) -> np.ndarray:
    """Indices of a class-stratified random subset.

    Every class keeps at least `min_per_class` examples so that a 1% subset of
    a small dataset still contains each label.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        k = max(min_per_class, int(round(fraction * len(idx))))
        chosen.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(chosen))


def make_synthetic(n_train: int = 300, n_val: int = 100, n_test: int = 200, size: int = 64, seed: int = 0) -> TaskData:
    """Offline toy task for tests: bright disc vs. bright square on noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]

    def sample(n):
        labels = rng.integers(0, 2, n)
        images = rng.normal(60, 20, (n, size, size))
        for img, label in zip(images, labels):
            cy, cx = rng.integers(size // 4, 3 * size // 4, 2)
            r = rng.integers(size // 10, size // 5)
            if label == 0:
                mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
            else:
                mask = (np.abs(yy - cy) <= r) & (np.abs(xx - cx) <= r)
            img[mask] += 120
        return Split(np.clip(images, 0, 255).astype(np.uint8), labels.astype(int))

    return TaskData("synthetic", ["disc", "square"], "synthetic shapes", sample(n_train), sample(n_val), sample(n_test))


def load_task(name: str, size: int = 224, root: str = "data") -> TaskData:
    if name == "synthetic":
        return make_synthetic()
    return load_medmnist(name, size=size, root=root)
