import numpy as np
import pandas as pd

from credit_risk import woe


def _data(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 0.8 * x)))).astype(int)
    return pd.Series(x), y


def test_numeric_bins_are_monotonic_and_large_enough():
    x, y = _data()
    b = woe.fit_numeric("x", x, y, max_bins=20, min_share=0.05)
    assert woe.is_monotonic(b)
    assert b.direction == 1                    # bad rate rises with x ...
    w = b.table["woe"].to_numpy()
    assert w[0] > 0 > w[-1]                    # ... so WoE (ln good/bad) falls
    assert (b.table["n"] >= 0.05 * len(y)).all()
    assert b.iv > 0.1


def test_u_shaped_relationship_is_forced_monotonic():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.uniform(-2, 2, 30000))
    y = (rng.random(len(x)) < 0.1 + 0.15 * x.to_numpy() ** 2).astype(int)
    b = woe.fit_numeric("x", x, y, max_bins=10, min_share=0.05)
    assert woe.is_monotonic(b)
    assert len(b.edges) >= 1


def test_woe_and_iv_formula():
    w, iv = woe.woe_iv(np.array([90.0, 10.0]), np.array([10.0, 90.0]))
    g = np.array([90.5, 10.5]) / 101
    bd = np.array([10.5, 90.5]) / 101
    assert np.allclose(w, np.log(g / bd))
    assert np.isclose(iv.sum(), ((g - bd) * np.log(g / bd)).sum())


def test_rare_missing_and_unseen_values_are_neutral():
    x, y = _data()
    x = x.copy()
    x.iloc[:20] = np.nan                       # 0.1% missing: too few to trust
    b = woe.fit_numeric("x", x, y, max_bins=10, min_share=0.05)
    assert b.transform(pd.Series([np.nan]))[0] == 0.0
    c = woe.fit_categorical("c", pd.Series(["a"] * 500 + ["b"] * 500), np.r_[np.zeros(500), np.ones(500)], 0.02)
    assert c.transform(pd.Series([None]))[0] == 0.0   # missingness never seen in training
    assert c.woe["a"] > 0 > c.woe["b"]


def test_transform_matches_bin_edges():
    x, y = _data()
    b = woe.fit_numeric("x", x, y, max_bins=10, min_share=0.05)
    e = b.edges[0]
    labels = b.labels(pd.Series([e, np.nextafter(e, np.inf)]))
    assert labels.iloc[0] != labels.iloc[1]    # bins are right-closed: (lo, e] then (e, hi]
