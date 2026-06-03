from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def compute_classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    metrics = {
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "PR_AUC": safe_pr_auc(y_true, proba),
        "ROC_AUC": safe_roc_auc(y_true, proba),
        "Brier_score": safe_brier(y_true, proba),
    }
    return metrics


def safe_pr_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    if len(np.unique(y_true)) < 2:
        return float(y_true.mean())
    return float(average_precision_score(y_true, proba))


def safe_roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, proba))


def safe_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(brier_score_loss(y_true, proba))
