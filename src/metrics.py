"""Evaluation metrics and validation-set threshold optimization for fraud detection."""
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def find_optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    min_recall: float = 0.0,
) -> Tuple[float, float]:
    """
    Find probability threshold maximizing F1 on the validation set
    (optionally subject to recall >= min_recall).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5, 0.0

    # precision and recall have length len(thresholds) + 1
    p = precision[:-1]
    r = recall[:-1]
    f1 = (2.0 * p * r) / np.clip(p + r, 1e-12, None)

    valid = r >= min_recall
    if not np.any(valid):
        best_idx = int(np.argmax(f1))
    else:
        masked_f1 = np.where(valid, f1, -1.0)
        best_idx = int(np.argmax(masked_f1))

    return float(thresholds[best_idx]), float(f1[best_idx])


def recall_at_fpr(y_true: np.ndarray, probs: np.ndarray, target_fpr: float = 0.001) -> float:
    """Compute highest Recall achievable while keeping False Positive Rate <= target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, probs)
    mask = fpr <= target_fpr
    if not np.any(mask):
        return 0.0
    return float(tpr[mask].max())


def evaluate_binary_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Comprehensive fraud detection evaluation dictionary."""
    y_true_int = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_int, preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true_int, probs)),
        "roc_auc": float(roc_auc_score(y_true_int, probs)),
        "precision": float(precision_score(y_true_int, preds, zero_division=0)),
        "recall": float(recall_score(y_true_int, preds, zero_division=0)),
        "f1": float(f1_score(y_true_int, preds, zero_division=0)),
        "recall_at_fpr_0.1pct": recall_at_fpr(y_true_int, probs, target_fpr=0.001),
        "alert_rate": float(preds.mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
