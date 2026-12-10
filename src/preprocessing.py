"""Leakage-safe preprocessing for ACSIncome.

Design (see docs/decisions_log.md for the reasoning behind each choice):
    * Split by household (SERIALNO) so members of one household never appear in two splits,
      while keeping the class ratio similar across splits (StratifiedGroupKFold).
    * All preprocessing parameters (medians, frequent categories, means, standard deviations)
      are learned from the TRAINING split only, inside a scikit-learn Pipeline.
    * Rare and unseen categorical codes are grouped into one "infrequent" column, so the
      encoder does not fail on codes that never appeared in training (important under shift).
    * The same preprocessing is used for every model, so differences between models are not
      caused by different preprocessing.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loading import FEATURE_GROUPS, SENSITIVE, TARGET

GROUP_COL = "SERIALNO"


# ---------------------------------------------------------------------------
# Feature lists
# ---------------------------------------------------------------------------
def get_feature_lists(include_sensitive: bool = False):
    """Return (numeric_features, categorical_features).

    SCHL is ordinal: its codes are ordered, so it is treated as numeric (scaled) rather than one-hot.
    Sensitive attributes are excluded by default; they stay in the DataFrame for subgroup evaluation.
    """
    numeric = FEATURE_GROUPS["numerical"] + FEATURE_GROUPS["ordinal"]
    categorical = [c for c in FEATURE_GROUPS["categorical"] if include_sensitive or c not in SENSITIVE]
    return numeric, categorical


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------
def build_preprocessor(include_sensitive: bool = False, min_frequency: float = 0.001) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer.

    numeric:     median imputation (safeguard) -> standard scaling
    categorical: most-frequent imputation (safeguard) -> one-hot encoding where categories
                 rarer than `min_frequency` in TRAINING data, and categories never seen in
                 training, are mapped to a single "infrequent" column.
    """
    numeric, categorical = get_feature_lists(include_sensitive)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency,
                                 sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",            # metadata, target and excluded features are never model inputs
        verbose_feature_names_out=True,
    )


def make_model_pipeline(model, include_sensitive: bool = False, min_frequency: float = 0.001) -> Pipeline:
    """Preprocessor + model in one Pipeline: calling .fit(X_train, y_train) learns everything from train only."""
    return Pipeline([
        ("preprocess", build_preprocessor(include_sensitive, min_frequency)),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def grouped_stratified_split(df: pd.DataFrame, seed: int, test_size: float = 0.2, val_size: float = 0.2,
                             group_col: str = GROUP_COL, target_col: str = TARGET):
    """Split row indices into train / validation / test.

    * Households (group_col) are never divided between splits.
    * The positive-class rate is kept approximately equal across splits.
    * test_size and val_size are fractions of the FULL dataset; default 60/20/20.
    """
    n_test_folds = round(1 / test_size)
    val_frac_of_rest = val_size / (1 - test_size)
    n_val_folds = round(1 / val_frac_of_rest)
    if not np.isclose(1 / n_test_folds, test_size) or not np.isclose(1 / n_val_folds, val_frac_of_rest):
        raise ValueError("Choose sizes so that 1/test_size and (1-test_size)/val_size are whole numbers "
                         "(e.g., test_size=0.2, val_size=0.2).")

    y = df[target_col].to_numpy()
    groups = df[group_col].to_numpy()
    all_idx = np.arange(len(df))

    outer = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(outer.split(all_idx, y, groups))

    inner = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest_idx, y[rest_idx], groups[rest_idx]))
    train_idx, val_idx = rest_idx[tr], rest_idx[va]

    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def check_no_group_overlap(df: pd.DataFrame, splits: dict, group_col: str = GROUP_COL) -> bool:
    """Raise if any household appears in more than one split."""
    names = list(splits)
    sets = {k: set(df[group_col].iloc[v]) for k, v in splits.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                raise AssertionError(f"{len(overlap)} households appear in both {names[i]} and {names[j]}")
    return True


def split_summary(df: pd.DataFrame, splits: dict, group_col: str = GROUP_COL, target_col: str = TARGET) -> pd.DataFrame:
    """Size, share, positive rate and number of households per split."""
    rows = {}
    for name, idx in splits.items():
        part = df.iloc[idx]
        rows[name] = {"n_rows": len(part),
                      "share": round(len(part) / len(df), 4),
                      "positive_rate": round(part[target_col].mean(), 4),
                      "n_households": part[group_col].nunique()}
    return pd.DataFrame(rows).T
