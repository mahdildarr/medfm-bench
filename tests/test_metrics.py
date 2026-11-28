import numpy as np
import pytest

from medfm.metrics import (auroc, balanced_accuracy, bootstrap_ci, evaluate,
                           expected_calibration_error, paired_bootstrap_test)


def onehot_proba(pred, k, conf=0.9):
    p = np.full((len(pred), k), (1 - conf) / (k - 1))
    p[np.arange(len(pred)), pred] = conf
    return p


def test_binary_auroc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]])) == 1.0
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    p = rng.random(5000)
    assert auroc(y, np.stack([1 - p, p], 1)) == pytest.approx(0.5, abs=0.03)


def test_multiclass_auroc_is_macro_ovr():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 400)
    logits = rng.normal(size=(400, 4)) + 1.5 * np.eye(4)[y]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert auroc(y, p) == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"))


def test_ece_zero_when_calibrated():
    # confidence 0.75 and exactly 75% correct in that bin
    y = np.array([0, 0, 0, 1])
    p = np.tile([0.75, 0.25], (4, 1))
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_ece_overconfident():
    y = np.array([0, 1, 0, 1])
    p = np.tile([0.99, 0.01], (4, 1))
    assert expected_calibration_error(y, p) == pytest.approx(0.49)


def test_balanced_accuracy_ignores_imbalance():
    y = np.array([0] * 90 + [1] * 10)
    p = onehot_proba(np.zeros(100, dtype=int), 2)
    assert balanced_accuracy(y, p) == 0.5


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.random(300) * 0.5, 0, 1)
    est = bootstrap_ci(auroc, y, np.stack([1 - p, p], 1), n_boot=300)
    assert est.low <= est.value <= est.high
    assert est.high - est.low < 0.15


def test_paired_test_detects_real_difference_and_not_noise():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 600)
    good = np.clip(y * 0.5 + rng.random(600) * 0.6, 0, 1)
    bad = rng.random(600)
    strong = paired_bootstrap_test(auroc, y, np.stack([1 - good, good], 1), np.stack([1 - bad, bad], 1), n_boot=500)
    assert strong["diff"] > 0.2 and strong["p_value"] < 0.01 and strong["low"] > 0
    same = paired_bootstrap_test(auroc, y, np.stack([1 - good, good], 1), np.stack([1 - good, good], 1), n_boot=200)
    assert same["diff"] == 0 and same["p_value"] == 1.0


def test_evaluate_returns_all_metrics():
    y = np.array([0, 1, 1, 0, 1, 0])
    p = onehot_proba(np.array([0, 1, 1, 0, 0, 0]), 2)
    res = evaluate(y, p, n_boot=50)
    assert set(res) == {"auroc", "balanced_acc", "accuracy", "ece"}
