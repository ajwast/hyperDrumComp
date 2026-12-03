"""Multi-label classification metrics and validation threshold tuning."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
)


def apply_thresholds(
    y_prob: np.ndarray, thresholds: Sequence[float] | float = 0.5
) -> np.ndarray:
    """Convert predicted probabilities ``(N, C)`` into binary multi-hot predictions."""
    thresh = np.asarray(thresholds, dtype=np.float32)
    return (y_prob >= thresh).astype(np.int32)


def tune_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thresh: float = 0.15,
    max_thresh: float = 0.85,
    step: float = 0.05,
) -> list[float]:
    """Find per-class probability thresholds maximizing F1 on validation data."""
    num_classes = y_true.shape[1]
    grid = np.arange(min_thresh, max_thresh + 1e-9, step)
    best_thresholds: list[float] = []

    for c in range(num_classes):
        yt = y_true[:, c].astype(np.int32)
        yp = y_prob[:, c]
        if yt.sum() == 0:
            best_thresholds.append(0.5)
            continue
        best_t = 0.5
        best_f1 = -1.0
        for t in grid:
            pred = (yp >= t).astype(np.int32)
            score = float(f1_score(yt, pred, zero_division=0))
            # Prefer thresholds closer to 0.5 on exact ties.
            if score > best_f1 or (
                abs(score - best_f1) < 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)
            ):
                best_f1 = score
                best_t = float(round(float(t), 4))
        best_thresholds.append(best_t)

    return best_thresholds


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    thresholds: Sequence[float] | float = 0.5,
) -> dict[str, Any]:
    """Compute aggregate and per-class metrics for multi-label drum predictions."""
    yt = y_true.astype(np.int32)
    y_pred = apply_thresholds(y_prob, thresholds=thresholds)

    micro_f1 = float(f1_score(yt, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(yt, y_pred, average="macro", zero_division=0))
    samples_f1 = float(f1_score(yt, y_pred, average="samples", zero_division=0))
    exact_match = float(np.mean(np.all(yt == y_pred, axis=1))) if len(yt) > 0 else 0.0

    prec, rec, f1, support = precision_recall_fscore_support(
        yt, y_pred, average=None, zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    ap_scores: list[float] = []
    for idx, name in enumerate(class_names):
        pos_count = int(yt[:, idx].sum())
        if pos_count > 0 and pos_count < len(yt):
            ap = float(average_precision_score(yt[:, idx], y_prob[:, idx]))
            ap_scores.append(ap)
        elif pos_count == len(yt):
            ap = 1.0
            ap_scores.append(ap)
        else:
            ap = 0.0

        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "ap": ap,
            "support": int(support[idx]),
        }

    mean_ap = float(np.mean(ap_scores)) if ap_scores else 0.0

    return {
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "samples_f1": samples_f1,
        "exact_match": exact_match,
        "mAP": mean_ap,
        "per_class": per_class,
    }
