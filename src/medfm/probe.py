"""Linear probing on frozen features.

A linear probe measures how linearly separable the classes are in a model's
representation, which isolates representation quality from fine-tuning tricks.
Following common practice (e.g. the DINOv2 and BiomedCLIP evaluations), the
L2 regularisation strength is chosen on the validation split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .metrics import auroc

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


@dataclass
class ProbeResult:
    C: float
    val_auroc: float
    test_proba: np.ndarray


def _full_proba(clf: LogisticRegression, X: np.ndarray, n_classes: int) -> np.ndarray:
    """predict_proba with columns for classes missing from the training subset."""
    proba = np.zeros((len(X), n_classes))
    proba[:, clf.classes_] = clf.predict_proba(X)
    return proba


def linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    c_grid=C_GRID,
    max_iter: int = 2000,
) -> ProbeResult:
    scaler = StandardScaler().fit(X_train)
    Xtr, Xva, Xte = (scaler.transform(X) for X in (X_train, X_val, X_test))

    best = None
    for C in c_grid:
        clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced")
        clf.fit(Xtr, y_train)
        score = auroc(y_val, _full_proba(clf, Xva, n_classes))
        if best is None or score > best[1]:
            best = (C, score, clf)

    C, val_score, clf = best
    return ProbeResult(C=C, val_auroc=val_score, test_proba=_full_proba(clf, Xte, n_classes))
