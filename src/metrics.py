"""Evaluation metrics used in every phase, so every number is computed by the same code."""

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)


def expected_calibration_error(y_true, prob_pos, n_bins: int = 10) -> float:
    """ECE with equal-width bins: weighted average gap between confidence and observed frequency.

    For each bin of predicted probability, compare the mean predicted probability of the positive
    class with the observed positive rate; weight each gap by the share of samples in the bin.
    """
    y_true = np.asarray(y_true)
    prob_pos = np.asarray(prob_pos)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(prob_pos, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            ece += mask.mean() * abs(prob_pos[mask].mean() - y_true[mask].mean())
    return float(ece)


def get_scores(model, X):
    """Return (probability of positive class or None, continuous score for ROC-AUC)."""
    if hasattr(model, "predict_proba"):
        try:
            prob = model.predict_proba(X)[:, 1]
            return prob, prob
        except AttributeError:      # e.g., SVC with probability=False
            pass
    return None, model.decision_function(X)


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    """Compute all project metrics for a fitted model (or Pipeline).

    Threshold-based metrics use model.predict (the default 0.5 decision rule).
    Probability metrics (Brier, log loss, ECE) are NaN if the model gives no probabilities.
    """
    y = np.asarray(y)
    pred = model.predict(X)
    prob, score = get_scores(model, X)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, score),
        "brier": np.nan, "log_loss": np.nan, "ece": np.nan,
    }
    if prob is not None:
        out["brier"] = brier_score_loss(y, prob)
        out["log_loss"] = log_loss(y, np.clip(prob, 1e-15, 1 - 1e-15))
        out["ece"] = expected_calibration_error(y, prob)
    return out


def evaluate_scores(y, prob_pos, threshold: float = 0.5) -> dict:
    """All project metrics from predicted positive-class probabilities (one prediction pass).

    Used in the robustness experiments, where each model is evaluated on many test sets.
    Predictions are prob > threshold, which matches model.predict for these binary classifiers
    (ties at exactly 0.5 go to the negative class, as in scikit-learn's argmax).
    """
    y = np.asarray(y)
    prob_pos = np.asarray(prob_pos)
    pred = (prob_pos > threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob_pos) if len(np.unique(y)) > 1 else np.nan,
        "brier": brier_score_loss(y, prob_pos),
        "log_loss": log_loss(y, np.clip(prob_pos, 1e-15, 1 - 1e-15), labels=[0, 1]),
        "ece": expected_calibration_error(y, prob_pos),
    }
