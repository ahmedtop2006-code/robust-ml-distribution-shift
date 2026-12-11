"""Statistical analysis helpers for the robustness results (Phase 10).

The unit of replication is the SEED: each seed has its own split, training sample, trained models and
test sets. All comparisons are therefore made over 10 seeds, paired by seed wherever two quantities
come from the same seed.
"""

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["accuracy", "balanced_accuracy", "f1", "roc_auc", "brier", "log_loss", "ece"]
FIXED_LABEL_RATES = [0.1, 0.2, 0.3, 0.5, 0.6, 0.7]


def load_results(path="results/tables/06_robustness_results.csv") -> pd.DataFrame:
    """Load the raw results and add a clean label-shift level ('source' for each seed's own rate)."""
    res = pd.read_csv(path)
    is_label = res["shift_type"] == "label"
    fixed = res["intensity"].round(4).isin(FIXED_LABEL_RATES)
    res["level"] = res["intensity"].astype(object)
    res.loc[is_label & ~fixed, "level"] = "source"
    res.loc[res["shift_type"] == "natural", "level"] = res.loc[res["shift_type"] == "natural", "shift_name"]
    return res


def add_degradation(res: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Shifted rows with paired changes d_<metric> = metric - metric(reference, same seed and model)."""
    ref = res[res["shift_type"] == "reference"].set_index(["seed", "model"])[metrics]
    out = res[res["shift_type"] != "reference"].copy()
    idx = pd.MultiIndex.from_frame(out[["seed", "model"]])
    for m in metrics:
        out[f"d_{m}"] = out[m].to_numpy() - ref[m].reindex(idx).to_numpy()
    return out


def t_ci(values, level: float = 0.95):
    """Mean and t-based confidence interval over seeds (assumes roughly normal seed-level values)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    mean = v.mean()
    if n < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return mean, mean - half, mean + half


def summarize_ci(df: pd.DataFrame, value: str, by) -> pd.DataFrame:
    """Mean, 95% CI, std and n of `value` per group (each row = one seed)."""
    rows = []
    for key, g in df.groupby(by):
        m, lo, hi = t_ci(g[value])
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by if isinstance(by, list) else [by], key)),
                     "mean": m, "ci_low": lo, "ci_high": hi, "std": g[value].std(ddof=1), "n_seeds": g[value].count()})
    return pd.DataFrame(rows)


def slope_per_seed(df: pd.DataFrame, x: str, y: str, by) -> pd.DataFrame:
    """Least-squares slope of y on x, fitted separately for every seed (and group)."""
    rows = []
    for key, g in df.groupby(by + ["seed"]):
        if g[x].nunique() > 1:
            slope = np.polyfit(g[x].astype(float), g[y].astype(float), 1)[0]
            rows.append({**dict(zip(by + ["seed"], key)), "slope": slope})
    return pd.DataFrame(rows)


def per_class_recalls(accuracy, balanced_accuracy, positive_rate):
    """Recover recall on positives (r1) and negatives (r0) from accuracy, balanced accuracy and positive rate.

    accuracy = pi*r1 + (1-pi)*r0 and balanced_accuracy = (r1 + r0)/2  ->  solve for r1, r0.
    """
    pi = np.asarray(positive_rate, dtype=float)
    acc = np.asarray(accuracy, dtype=float)
    bal = np.asarray(balanced_accuracy, dtype=float)
    r1 = (acc - 2 * bal * (1 - pi)) / (2 * pi - 1)
    r0 = 2 * bal - r1
    return r1, r0


def friedman_and_pairwise(wide: pd.DataFrame):
    """Friedman test across models (columns) over seeds (rows), then Holm-corrected pairwise Wilcoxon tests.

    Used only for the planned question 'do the models differ in degradation?' (H3).
    """
    stat, p = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    pairs = []
    cols = list(wide.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            diff = wide[cols[i]] - wide[cols[j]]
            w = stats.wilcoxon(wide[cols[i]], wide[cols[j]]) if (diff != 0).any() else None
            pairs.append({"model_a": cols[i], "model_b": cols[j], "mean_diff_a_minus_b": diff.mean(),
                          "seeds_a_better": int((diff > 0).sum()), "p_raw": w.pvalue if w else 1.0})
    pairs = pd.DataFrame(pairs).sort_values("p_raw").reset_index(drop=True)
    m = len(pairs)
    adj, running = [], 0.0
    for k, p_raw in enumerate(pairs["p_raw"]):          # Holm step-down
        running = max(running, min(1.0, (m - k) * p_raw))
        adj.append(running)
    pairs["p_holm"] = adj
    return {"friedman_stat": stat, "friedman_p": p}, pairs
