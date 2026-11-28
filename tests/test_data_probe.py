import numpy as np
import pytest

from medfm.data import make_synthetic, stratified_subset
from medfm.probe import linear_probe
from medfm.zeroshot import class_prompts, zero_shot_proba


def test_stratified_subset_keeps_every_class():
    labels = np.array([0] * 980 + [1] * 15 + [2] * 5)
    idx = stratified_subset(labels, 0.01, seed=0)
    counts = np.bincount(labels[idx], minlength=3)
    assert counts[0] == 10 and counts[1] >= 2 and counts[2] >= 2
    assert len(np.unique(idx)) == len(idx)


def test_stratified_subset_is_reproducible_and_full():
    labels = np.random.default_rng(0).integers(0, 3, 500)
    assert np.array_equal(stratified_subset(labels, 0.1, 7), stratified_subset(labels, 0.1, 7))
    assert not np.array_equal(stratified_subset(labels, 0.1, 7), stratified_subset(labels, 0.1, 8))
    assert len(stratified_subset(labels, 1.0, 0)) == 500
    with pytest.raises(ValueError):
        stratified_subset(labels, 0.0, 0)


def test_linear_probe_separable_features():
    rng = np.random.default_rng(0)
    def make(n):
        y = rng.integers(0, 3, n)
        return rng.normal(size=(n, 16)) + 3 * np.eye(3, 16)[y], y
    (Xtr, ytr), (Xva, yva), (Xte, yte) = make(300), make(100), make(200)
    res = linear_probe(Xtr, ytr, Xva, yva, Xte, n_classes=3)
    assert res.test_proba.shape == (200, 3)
    assert np.allclose(res.test_proba.sum(1), 1)
    assert (res.test_proba.argmax(1) == yte).mean() > 0.9


def test_linear_probe_handles_class_missing_from_subset():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 8))
    y_train = np.array([0, 1] * 30)  # class 2 never seen in training
    res = linear_probe(X, y_train, X[:20], np.array([0, 1, 2, 0] * 5), X[:10], n_classes=3)
    assert res.test_proba.shape == (10, 3)
    assert np.all(res.test_proba[:, 2] == 0)


def test_zero_shot_picks_matching_text():
    import torch
    vocab = {"disc": torch.tensor([1.0, 0.0]), "square": torch.tensor([0.0, 1.0])}
    def encoder(prompts):
        return torch.stack([vocab["disc"] if "disc" in p else vocab["square"] for p in prompts])
    prompts = class_prompts("synthetic", ["disc", "square"])
    feats = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    proba = zero_shot_proba(feats, encoder, prompts)
    assert proba.argmax(1).tolist() == [0, 1]


def test_breast_prompts_use_readable_names():
    prompts = class_prompts("breastmnist", ["malignant", "normal, benign"])
    assert "benign" in prompts[1][0] and "normal, benign" not in prompts[1][0]


def test_synthetic_task_shapes():
    task = make_synthetic(n_train=20, n_val=10, n_test=10)
    assert task.train.images.shape == (20, 64, 64) and task.train.images.dtype == np.uint8
    assert task.n_classes == 2
