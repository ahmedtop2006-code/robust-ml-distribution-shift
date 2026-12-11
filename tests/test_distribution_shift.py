"""Property tests for src/distribution_shift.py. Run from the repository root with:  python -m pytest tests

Each test checks a property the methodology depends on, on small synthetic data.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.distribution_shift import (covariate_shift_indices, label_shift_indices,  # noqa: E402
                                    reference_indices, subpopulation_mask)


@pytest.fixture
def pool():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"AGEP": rng.integers(17, 90, n), "WKHP": rng.integers(1, 80, n),
                      "SCHL": rng.integers(1, 25, n)})
    y = (rng.random(n) < 0.4).astype(int)
    return X, y


def test_size_is_constant_and_rows_unique(pool):
    X, y = pool
    for alpha in [0, 0.5, 1]:
        idx = covariate_shift_indices(X, "older_workers", alpha, n=500, seed=1)
        assert len(idx) == 500 and len(np.unique(idx)) == 500
    for rate in [0.1, None, 0.7]:
        idx = label_shift_indices(y, rate, n=500, seed=1)
        assert len(idx) == 500 and len(np.unique(idx)) == 500


def test_alpha_one_is_only_subpopulation(pool):
    X, _ = pool
    idx = covariate_shift_indices(X, "part_time", 1.0, n=500, seed=2)
    assert subpopulation_mask(X.iloc[idx], "part_time").all()


def test_subpopulation_share_increases_with_alpha(pool):
    X, _ = pool
    shares = [subpopulation_mask(X.iloc[covariate_shift_indices(X, "low_education", a, n=800, seed=3)],
                                 "low_education").mean() for a in [0, 0.25, 0.5, 1.0]]
    assert all(b > a for a, b in zip(shares, shares[1:]))


def test_label_rate_is_exact(pool):
    _, y = pool
    for rate in [0.1, 0.3, 0.6]:
        idx = label_shift_indices(y, rate, n=500, seed=4)
        assert abs(y[idx].mean() - rate) < 1e-9


def test_same_seed_same_sample(pool):
    X, y = pool
    assert np.array_equal(covariate_shift_indices(X, "older_workers", 0.5, 300, 7),
                          covariate_shift_indices(X, "older_workers", 0.5, 300, 7))
    assert np.array_equal(label_shift_indices(y, 0.2, 300, 7), label_shift_indices(y, 0.2, 300, 7))


def test_impossible_level_raises(pool):
    X, y = pool
    with pytest.raises(ValueError):
        label_shift_indices(y, 0.99, n=3000, seed=0)
    with pytest.raises(ValueError):
        covariate_shift_indices(X, "older_workers", 1.0, n=3900, seed=0)


def test_reference_excludes_shifted_rows(pool):
    X, _ = pool
    shifted = covariate_shift_indices(X, "older_workers", 0.5, n=500, seed=5)
    ref = reference_indices(len(X), shifted, n=500, seed=5)
    assert len(np.intersect1d(shifted, ref)) == 0
