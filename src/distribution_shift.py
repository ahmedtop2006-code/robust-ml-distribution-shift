"""Controlled distribution shift by resampling real rows, and tools to measure shift magnitude.

Design principles (see notebooks/05_distribution_shift.ipynb for the reasoning):
    * Shift is created ONLY by choosing which real rows enter a test set. No feature value or label
      is ever edited, so every test example is a real record.
    * Models are trained once on unshifted data; only the evaluation set is shifted.
    * Every shifted test set has the same size `n`, so metric noise does not depend on the shift level.
    * Sampling is without replacement and raises an error if a level cannot be built.

Covariate shift (p(x) changes, p(y|x) unchanged)
    A fraction `alpha` of the test set is drawn from a named subpopulation defined by ONE feature;
    the rest is drawn uniformly from the remaining pool. Selection depends only on x, so the
    relationship between x and y is untouched. alpha = 0 is an ordinary random test set.

Label shift (p(y) changes, p(x|y) unchanged)
    The test set is drawn with a chosen positive-class rate; within each class rows are drawn
    uniformly, so the distribution of features given the class is untouched.

Concept shift (p(y|x) changes) is deliberately NOT simulated: it would require falsifying labels.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Subpopulations for covariate shift. Each is a realistic deployment scenario defined on one feature.
SUBPOPULATIONS = {
    "older_workers": {
        "feature": "AGEP",
        "description": "Age 55 or older (upper quartile of age in the training data)",
        "rule": lambda s: s >= 55,
    },
    "part_time": {
        "feature": "WKHP",
        "description": "Usually works fewer than 35 hours per week (US BLS part-time definition)",
        "rule": lambda s: s < 35,
    },
    "low_education": {
        "feature": "SCHL",
        "description": "High-school diploma, GED or less (SCHL code 17 or lower)",
        "rule": lambda s: s <= 17,
    },
}

# Shift intensities (fixed before any model is evaluated under shift; justified in notebook 05).
COVARIATE_ALPHAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
LABEL_RATES = [0.10, 0.20, 0.30, None, 0.50, 0.60, 0.70]   # None = the pool's own rate (no shift)
SHIFTED_TEST_N = 5_000

# Natural geographic shift: same survey year (2018), so variable coding is identical to training.
NATURAL_TARGET_STATES = ["TX", "FL", "NY", "PA", "IL", "AL"]


def subpopulation_mask(X: pd.DataFrame, name: str) -> np.ndarray:
    """Boolean array: True where a row belongs to the named subpopulation."""
    spec = SUBPOPULATIONS[name]
    return spec["rule"](X[spec["feature"]]).to_numpy()


def covariate_shift_indices(X_pool: pd.DataFrame, subpopulation: str, alpha: float,
                            n: int = SHIFTED_TEST_N, seed: int = 0) -> np.ndarray:
    """Positions (into X_pool) of a covariate-shifted test set of size n.

    round(alpha * n) rows come from the subpopulation; the rest are drawn uniformly from all
    remaining rows (which also contain some subpopulation members, in their natural proportion).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    rng = np.random.default_rng(seed)
    in_sub = np.flatnonzero(subpopulation_mask(X_pool, subpopulation))
    n_sub = int(round(alpha * n))
    if n_sub > len(in_sub):
        raise ValueError(f"Only {len(in_sub)} rows in '{subpopulation}', need {n_sub}")
    chosen_sub = rng.choice(in_sub, size=n_sub, replace=False)
    remaining = np.setdiff1d(np.arange(len(X_pool)), chosen_sub, assume_unique=True)
    if n - n_sub > len(remaining):
        raise ValueError("Pool too small for the requested test size")
    chosen_rest = rng.choice(remaining, size=n - n_sub, replace=False)
    return rng.permutation(np.concatenate([chosen_sub, chosen_rest]))


def label_shift_indices(y_pool, target_rate, n: int = SHIFTED_TEST_N, seed: int = 0) -> np.ndarray:
    """Positions (into y_pool) of a test set of size n with the given positive-class rate.

    target_rate=None keeps the pool's own positive rate (a stratified random sample: no shift).
    """
    y = np.asarray(y_pool)
    if target_rate is None:
        target_rate = y.mean()
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = int(round(target_rate * n))
    n_neg = n - n_pos
    if n_pos > len(pos) or n_neg > len(neg):
        raise ValueError(f"Cannot build rate {target_rate:.2f}: need {n_pos} pos / {n_neg} neg, "
                         f"have {len(pos)} / {len(neg)}")
    chosen = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    return rng.permutation(chosen)


def reference_indices(n_pool: int, exclude, n: int = SHIFTED_TEST_N, seed: int = 0) -> np.ndarray:
    """A uniform random sample of the pool that shares no rows with `exclude` (for shift measurement)."""
    rng = np.random.default_rng(seed + 10_000)
    available = np.setdiff1d(np.arange(n_pool), np.asarray(exclude))
    return rng.choice(available, size=min(n, len(available)), replace=False)


def domain_classifier_auc(X_reference: pd.DataFrame, X_other: pd.DataFrame, preprocessor,
                          seed: int = 0, folds: int = 5) -> float:
    """How distinguishable two samples are from their features alone (ROC-AUC, cross-validated).

    A logistic regression learns to tell 'reference' rows from 'other' rows, using the preprocessing
    fitted on the training data. AUC ~ 0.5: indistinguishable (no detectable shift in x);
    AUC -> 1: completely different. Labels (income) are NOT used.
    Limitation: a linear classifier only detects differences it can express in the encoded features.
    """
    Z = preprocessor.transform(pd.concat([X_reference, X_other], axis=0))
    d = np.r_[np.zeros(len(X_reference)), np.ones(len(X_other))]
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=2000)
    return float(cross_val_score(clf, Z, d, cv=cv, scoring="roc_auc").mean())


def unseen_category_share(X_target: pd.DataFrame, X_train: pd.DataFrame, column: str) -> float:
    """Share of target rows whose code in `column` never appears in the training data."""
    return float((~X_target[column].isin(set(X_train[column].unique()))).mean())
