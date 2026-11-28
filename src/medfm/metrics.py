"""Classification metrics with uncertainty estimates.

All functions take integer labels of shape (n,) and class probabilities of
shape (n, k). Binary tasks use k = 2.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def auroc(y: np.ndarray, proba: np.ndarray) -> float:
    """Binary AUROC, or macro one-vs-rest AUROC for multi-class."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    if proba.shape[1] == 2:
        return float(roc_auc_score(y, proba[:, 1]))
    present = np.unique(y)
    # restrict to classes present in y so bootstrap resamples stay defined
    scores = [roc_auc_score(y == c, proba[:, c]) for c in present]
    return float(np.mean(scores))


def balanced_accuracy(y: np.ndarray, proba: np.ndarray) -> float:
    with warnings.catch_warnings():  # bootstrap resamples can miss a class
        warnings.simplefilter("ignore", UserWarning)
        return float(balanced_accuracy_score(y, proba.argmax(axis=1)))


def accuracy(y: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean(proba.argmax(axis=1) == y))


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins (Guo et al., 2017)."""
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, proba: np.ndarray, n_bins: int = 10):
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            centers.append(confidence[mask].mean())
            accs.append(correct[mask].mean())
            counts.append(int(mask.sum()))
    return np.array(centers), np.array(accs), np.array(counts)


METRICS = {
    "auroc": auroc,
    "balanced_acc": balanced_accuracy,
    "accuracy": accuracy,
    "ece": expected_calibration_error,
}


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_ci(metric, y, proba, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Estimate:
    """Percentile bootstrap confidence interval over test samples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        value = metric(y[idx], proba[idx])
        if not np.isnan(value):
            stats.append(value)
    low, high = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(metric(y, proba), float(low), float(high))


def paired_bootstrap_test(metric, y, proba_a, proba_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Compare two models evaluated on the same test samples.

    Resamples test indices jointly so the pairing is preserved. Returns the
    observed difference (a - b), its 95% interval and a two-sided p-value for
    the null hypothesis of no difference.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    observed = metric(y, proba_a) - metric(y, proba_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = metric(y[idx], proba_a[idx]) - metric(y[idx], proba_b[idx])
        if not np.isnan(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    low, high = np.percentile(diffs, [2.5, 97.5])
    # shift the bootstrap distribution to the null and count extreme values
    centered = diffs - diffs.mean()
    p = float((np.sum(np.abs(centered) >= abs(observed)) + 1) / (len(diffs) + 1))
    return {"diff": float(observed), "low": float(low), "high": float(high), "p_value": p}


def evaluate(y, proba, n_boot: int = 1000, seed: int = 0) -> dict[str, Estimate]:
    y = np.asarray(y).astype(int)
    return {name: bootstrap_ci(fn, y, proba, n_boot=n_boot, seed=seed) for name, fn in METRICS.items()}
