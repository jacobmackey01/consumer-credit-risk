import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from credit_risk import validation as v


def test_psi_zero_for_identical_samples():
    x = np.random.default_rng(0).normal(size=5000)
    assert v.psi(x, x) < 1e-9


def test_psi_from_shares_by_hand():
    e = np.array([0.5, 0.5])
    a = np.array([0.8, 0.2])
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert np.isclose(v.psi_from_shares(e, a), expected)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(size=20000)
    small, big = v.psi(base, rng.normal(0.1, 1, 20000)), v.psi(base, rng.normal(1.0, 1, 20000))
    assert small < 0.1 < 0.25 < big


def test_csi_on_labels():
    tr = pd.Series(["a"] * 50 + ["b"] * 50)
    te = pd.Series(["a"] * 80 + ["b"] * 20)
    assert np.isclose(v.csi(tr, te), v.psi_from_shares([0.5, 0.5], [0.8, 0.2]))


def test_auc_gini_ks_match_reference_implementations():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 3000)
    s = y * 0.7 + rng.normal(size=3000)
    s[:300] = np.round(s[:300])                # some ties
    assert np.isclose(v.auc(y, s), roc_auc_score(y, s))
    assert np.isclose(v.gini(y, s), 2 * roc_auc_score(y, s) - 1)
    assert np.isclose(v.ks(y, s), ks_2samp(s[y == 1], s[y == 0]).statistic)


def test_bootstrap_gap_is_zero_for_the_same_score():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    s = rng.normal(size=500) + y
    out = v.bootstrap_gini_gap(y, s, s, reps=50, seed=0)
    assert out["gap"] == 0 and out["lo"] == 0 and out["hi"] == 0
