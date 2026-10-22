"""Discrimination, calibration and stability metrics, written out in full.

All functions take `score` oriented so that a HIGHER score means HIGHER risk
(a PD, a grade number, an interest rate) unless stated otherwise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auc(y: np.ndarray, risk: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) identity; ties count half."""
    y = np.asarray(y, bool)
    r = rankdata(np.asarray(risk, float))
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gini(y: np.ndarray, risk: np.ndarray) -> float:
    return 2 * auc(y, risk) - 1


def ks(y: np.ndarray, risk: np.ndarray) -> float:
    """Kolmogorov-Smirnov: max gap between the cumulative risk distributions of bads and goods."""
    y = np.asarray(y, bool)
    risk = np.asarray(risk, float)
    vals = np.unique(risk)
    cb = np.searchsorted(np.sort(risk[y]), vals, side="right") / y.sum()
    cg = np.searchsorted(np.sort(risk[~y]), vals, side="right") / (~y).sum()
    return float(np.max(np.abs(cb - cg)))


def brier(y: np.ndarray, pd_: np.ndarray) -> float:
    return float(np.mean((np.asarray(pd_, float) - np.asarray(y, float)) ** 2))


def calibration_table(y: np.ndarray, pd_: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed bad rate by decile of predicted PD."""
    df = pd.DataFrame({"y": np.asarray(y, float), "pd": np.asarray(pd_, float)})
    df["decile"] = pd.qcut(df["pd"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    t = df.groupby("decile", observed=True).agg(loans=("y", "size"), predicted=("pd", "mean"),
                                                observed=("y", "mean"))
    t["gap"] = t["observed"] - t["predicted"]
    return t.reset_index()


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with bins at the expected sample's quantiles.

    PSI = sum((a - e) * ln(a / e)). Rule of thumb: < 0.10 stable,
    0.10-0.25 watch, > 0.25 significant shift.
    """
    expected = np.asarray(expected, float)
    actual = np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected, side="right"), minlength=len(edges) + 1) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1) / len(actual)
    return psi_from_shares(e, a, eps)


def psi_from_shares(e: np.ndarray, a: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(e, float), eps, None)
    a = np.clip(np.asarray(a, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def csi(train_labels: pd.Series, test_labels: pd.Series) -> float:
    """Characteristic stability index: PSI over a feature's own scorecard bins."""
    levels = sorted(set(train_labels) | set(test_labels))
    e = train_labels.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    a = test_labels.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    return psi_from_shares(e, a)


def summary(y: np.ndarray, risk: np.ndarray, pd_: np.ndarray | None = None) -> dict:
    out = {"n": int(len(y)), "bad_rate": float(np.mean(y)), "gini": gini(y, risk),
           "auc": auc(y, risk), "ks": ks(y, risk)}
    if pd_ is not None:
        out.update(mean_pd=float(np.mean(pd_)), brier=brier(y, pd_))
    return out


def bootstrap_gini_gap(y: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray,
                       reps: int, seed: int) -> dict:
    """Paired bootstrap of Gini(a) - Gini(b) on the same resampled loans."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(risk_a), np.asarray(risk_b)
    n = len(y)
    gaps = np.empty(reps)
    for i in range(reps):
        idx = rng.integers(0, n, n)
        gaps[i] = gini(y[idx], a[idx]) - gini(y[idx], b[idx])
    return {"gap": gini(y, a) - gini(y, b), "lo": float(np.quantile(gaps, 0.025)),
            "hi": float(np.quantile(gaps, 0.975)), "share_positive": float(np.mean(gaps > 0)),
            "reps": reps}
