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
