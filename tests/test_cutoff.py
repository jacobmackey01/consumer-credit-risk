import numpy as np
import pytest

from credit_risk import strategy as st


def test_breakeven_pd_gives_zero_profit():
    e = st.Economics(apr=0.30, funding=0.06, servicing=0.03, lgd=0.7, ead=0.95)
    assert np.isclose(e.breakeven_pd, (0.30 - 0.09) / (0.30 + 0.7 * 0.95))
    assert np.isclose(e.profit(np.array([e.breakeven_pd]), np.array([1000.0]))[0], 0.0)
    assert e.profit(np.array([e.breakeven_pd - 0.01]), np.array([1.0]))[0] > 0
    assert e.profit(np.array([e.breakeven_pd + 0.01]), np.array([1.0]))[0] < 0


def test_profit_and_expected_loss_by_hand():
    e = st.Economics(apr=0.2, funding=0.05, servicing=0.0, lgd=0.5, ead=1.0)
    # good loan: earns 20% less 5% funding; bad loan: loses 50% plus funding
    assert np.allclose(e.profit(np.array([0.0, 1.0]), np.array([100.0, 100.0])), [15.0, -55.0])
    assert np.isclose(e.expected_loss(np.array([0.1]), np.array([1000.0]))[0], 50.0)


def test_cutoff_curve_orders_by_score_and_ends_at_full_book():
    score = np.array([5, 4, 3, 2, 1.0])        # higher = safer
    bad = np.array([0, 0, 1, 0, 1])
    pd_ = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    amt = np.full(5, 100.0)
    e = st.Economics(apr=0.3, funding=0.0, servicing=0.0, lgd=1.0, ead=1.0)
    c = st.cutoff_curve(score, pd_, bad, amt, e, steps=5)
    assert c["approved"].tolist() == [1, 2, 3, 4, 5]
    assert c["bad_rate"].tolist() == pytest.approx([0, 0, 1 / 3, 1 / 4, 2 / 5])
    assert c["realised_profit"].iloc[-1] == pytest.approx(e.profit(bad, amt).sum())


def test_score_threshold_and_apply():
    score = np.array([600, 580, 560, 540, 520.0])
    pd_ = np.array([0.05, 0.1, 0.2, 0.3, 0.4])
    t = st.score_threshold(score, pd_, breakeven=0.25)
    assert t == 560
    e = st.Economics(apr=0.3, funding=0.0, servicing=0.0, lgd=1.0, ead=1.0)
    out = st.apply_cutoff(t, score, np.array([0, 0, 1, 1, 1]), np.full(5, 1.0), e)
    assert out["approval_rate"] == pytest.approx(0.6)
    assert out["bad_rate_approved"] == pytest.approx(1 / 3)
    assert out["bad_rate_declined"] == pytest.approx(1.0)
    assert st.score_threshold(score, pd_, breakeven=0.01) == np.inf
