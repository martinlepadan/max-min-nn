import numpy as np


def r2_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def balanced_acc(y_true, y_pred) -> float:
    """Mean of the recalls of the two classes, both thresholded at 0.5. Unlike accuracy, it
    does not reward a constant predictor on an imbalanced dataset."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    pos, neg = y_true > 0.5, y_true <= 0.5
    return 0.5 * (np.mean(y_pred[pos] > 0.5) + np.mean(y_pred[neg] <= 0.5))