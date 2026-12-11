"""Reusable experiment helpers.

One "run" = one seed:
    1. grouped, stratified train/val/test split   (depends on split_seed)
    2. stratified training sample of `train_n` rows (depends on split_seed)
    3. fit each model with fixed hyperparameters    (depends on model_seed)
    4. evaluate on the given evaluation set

Separating split_seed and model_seed lets us measure where variability comes from.
"""

import time

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loading import TARGET
from src.metrics import evaluate
from src.models import BASELINE_PARAMS, MODEL_NAMES, make_model
from src.preprocessing import grouped_stratified_split, make_model_pipeline


def prepare_run_data(df: pd.DataFrame, split_seed: int, train_n: int = 10_000, splits: dict = None):
    """Return a dict with X/y for the training sample, validation and test sets.

    `splits` can be passed in to avoid recomputing the (slow) grouped split.
    """
    if splits is None:
        splits = grouped_stratified_split(df, seed=split_seed)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_tr_full, y_tr_full = X.iloc[splits["train"]], y.iloc[splits["train"]]
    X_train, _, y_train, _ = train_test_split(X_tr_full, y_tr_full, train_size=train_n,
                                              stratify=y_tr_full, random_state=split_seed)
    return {
        "splits": splits,
        "X_train": X_train, "y_train": y_train,
        "X_val": X.iloc[splits["val"]], "y_val": y.iloc[splits["val"]],
        "X_test": X.iloc[splits["test"]], "y_test": y.iloc[splits["test"]],
    }


def fit_models(X_train, y_train, model_seed: int, models=None, params=None, probability: bool = True):
    """Fit each model (inside the leakage-safe pipeline) and return {name: (fitted_pipeline, fit_seconds)}."""
    models = models or MODEL_NAMES
    params = params or BASELINE_PARAMS
    fitted = {}
    for name in models:
        pipe = make_model_pipeline(make_model(name, seed=model_seed, probability=probability, **params[name]))
        t0 = time.time()
        pipe.fit(X_train, y_train)
        fitted[name] = (pipe, time.time() - t0)
    return fitted


def evaluate_models(fitted: dict, X_eval, y_eval, **info) -> list:
    """Evaluate every fitted model on one evaluation set; `info` is added to every row (seed, condition, ...)."""
    rows = []
    for name, (pipe, fit_s) in fitted.items():
        rows.append({"model": name, **info, "fit_seconds": round(fit_s, 2), **evaluate(pipe, X_eval, y_eval)})
    return rows


def summarize(results: pd.DataFrame, metrics, by="model") -> pd.DataFrame:
    """Mean, standard deviation, min, max and range of each metric per group."""
    agg = results.groupby(by)[list(metrics)].agg(["mean", "std", "min", "max"])
    for m in metrics:
        agg[(m, "range")] = agg[(m, "max")] - agg[(m, "min")]
    return agg.sort_index(axis=1, level=0, sort_remaining=False)


# ---------------------------------------------------------------------------
# Robustness experiments (Phase 9)
# ---------------------------------------------------------------------------
def build_eval_sets(X_pool, y_pool, seed: int, natural: dict = None):
    """All evaluation sets for one seed, each of size SHIFTED_TEST_N.

    Returns a list of (shift_type, shift_name, intensity, X, y):
      * ("reference", "uniform", 0.0)        - random sample of the source test pool (in-distribution)
      * ("covariate", <subpopulation>, alpha) - for alpha > 0
      * ("label", "positive_rate", rate)      - rate = target positive rate (the source rate included)
      * ("natural", <state>, nan)             - random sample of another state's 2018 data
    """
    import numpy as np
    from src.distribution_shift import (COVARIATE_ALPHAS, LABEL_RATES, SHIFTED_TEST_N, SUBPOPULATIONS,
                                        covariate_shift_indices, label_shift_indices)
    n = SHIFTED_TEST_N
    sets = []
    ref = covariate_shift_indices(X_pool, next(iter(SUBPOPULATIONS)), 0.0, n, seed)
    sets.append(("reference", "uniform", 0.0, X_pool.iloc[ref], y_pool.iloc[ref]))
    for name in SUBPOPULATIONS:
        for a in COVARIATE_ALPHAS:
            if a == 0:
                continue
            idx = covariate_shift_indices(X_pool, name, a, n, seed)
            sets.append(("covariate", name, a, X_pool.iloc[idx], y_pool.iloc[idx]))
    for r in LABEL_RATES:
        idx = label_shift_indices(y_pool, r, n, seed)
        rate = float(np.asarray(y_pool).mean()) if r is None else r
        sets.append(("label", "positive_rate", round(rate, 4), X_pool.iloc[idx], y_pool.iloc[idx]))
    for state, (Xs, ys) in (natural or {}).items():
        samp = Xs.sample(n=min(n, len(Xs)), random_state=seed).index
        sets.append(("natural", state, float("nan"), Xs.loc[samp], ys.loc[samp]))
    return sets


def run_robustness_seed(df, seed: int, natural: dict = None, splits: dict = None, train_n: int = 10_000):
    """Train the five models once on unshifted data (this seed) and evaluate them on every eval set."""
    from src.metrics import evaluate_scores
    d = prepare_run_data(df, split_seed=seed, train_n=train_n, splits=splits)
    X_pool, y_pool = d["X_test"].reset_index(drop=True), d["y_test"].reset_index(drop=True)
    fitted = fit_models(d["X_train"], d["y_train"], model_seed=seed)
    rows = []
    for shift_type, shift_name, intensity, X, y in build_eval_sets(X_pool, y_pool, seed, natural):
        for model, (pipe, fit_s) in fitted.items():
            prob = pipe.predict_proba(X)[:, 1]
            rows.append({"seed": seed, "model": model, "shift_type": shift_type, "shift_name": shift_name,
                         "intensity": intensity, "n": len(y), "eval_positive_rate": float(y.mean()),
                         "fit_seconds": round(fit_s, 2), **evaluate_scores(y, prob)})
    return rows, fitted, d
