"""Expected loss, unit economics and the approval cut-off.

One-year view per loan of amount A:

    profit = A * [ (1 - PD) * APR  -  PD * LGD * EAD  -  funding  -  servicing ]

  * performing loans earn the APR for the year; defaulted loans earn nothing
    (conservative: in reality some interest arrives before default);
  * EAD is a share of the amount lent (estimated from the data);
  * funding and servicing are paid on every loan.

Expected loss is EL = PD x LGD x EAD x A. Profit is positive exactly when
PD < (APR - funding - servicing) / (APR + LGD * EAD), the break-even PD, so the
profit-maximising rule is "approve if PD is below break-even" and the cut-off
score is where the calibrated PD crosses it.

The same formula with the observed 12-month default flag in place of PD gives
the *realised* profit of a cut-off, which is how it is checked out of time.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class Economics:
    apr: float = config.APR
    funding: float = config.FUNDING_COST
    servicing: float = config.SERVICING_COST
    lgd: float = config.LGD_FALLBACK
    ead: float = config.EAD_FACTOR_FALLBACK

    def with_(self, **kw) -> "Economics":
        return replace(self, **kw)

    @property
    def breakeven_pd(self) -> float:
        return (self.apr - self.funding - self.servicing) / (self.apr + self.lgd * self.ead)

    def profit(self, pd_or_bad: np.ndarray, amount: np.ndarray) -> np.ndarray:
        p = np.asarray(pd_or_bad, float)
        return np.asarray(amount, float) * ((1 - p) * self.apr - p * self.lgd * self.ead
                                            - self.funding - self.servicing)

    def expected_loss(self, pd_: np.ndarray, amount: np.ndarray) -> np.ndarray:
        return np.asarray(pd_, float) * self.lgd * self.ead * np.asarray(amount, float)


def cutoff_curve(rank_safe: np.ndarray, pd_: np.ndarray, bad: np.ndarray, amount: np.ndarray,
                 econ: Economics, steps: int = 100) -> pd.DataFrame:
    """Approve the top x% by `rank_safe` (higher = safer) for x = 1..100%.

    Returns, for each approval rate, the observed bad rate, the mean predicted
    PD, expected loss per EUR lent, and expected and realised profit.
    """
    order = np.argsort(-np.asarray(rank_safe, float), kind="stable")
    pd_, bad, amount = (np.asarray(a, float)[order] for a in (pd_, bad, amount))
    exp_profit = np.cumsum(econ.profit(pd_, amount))
    real_profit = np.cumsum(econ.profit(bad, amount))
    el = np.cumsum(econ.expected_loss(pd_, amount))
    vol = np.cumsum(amount)
    n = len(order)
    rows = []
    for k in range(1, steps + 1):
        m = max(int(round(n * k / steps)), 1)
        rows.append({
            "approval_rate": m / n,
            "approved": m,
            "bad_rate": bad[:m].mean(),
            "mean_pd": pd_[:m].mean(),
            "el_per_eur": el[m - 1] / vol[m - 1],
            "expected_profit": exp_profit[m - 1],
            "realised_profit": real_profit[m - 1],
            "realised_return": real_profit[m - 1] / vol[m - 1],
        })
    return pd.DataFrame(rows)


def apply_cutoff(pd_threshold_score: float, score: np.ndarray, bad: np.ndarray,
                 amount: np.ndarray, econ: Economics) -> dict:
    """Approve loans with score >= threshold (higher score = safer)."""
    score, bad, amount = (np.asarray(a, float) for a in (score, bad, amount))
    ok = score >= pd_threshold_score
    prof = econ.profit(bad, amount)
    return {
        "approval_rate": float(ok.mean()),
        "bad_rate_approved": float(bad[ok].mean()) if ok.any() else float("nan"),
        "bad_rate_declined": float(bad[~ok].mean()) if (~ok).any() else float("nan"),
        "realised_profit": float(prof[ok].sum()),
        "realised_profit_all": float(prof.sum()),
        "realised_return": float(prof[ok].sum() / amount[ok].sum()) if ok.any() else float("nan"),
        "volume_approved": float(amount[ok].sum()),
    }


def score_threshold(score: np.ndarray, pd_: np.ndarray, breakeven: float) -> float:
    """Lowest score whose calibrated PD is below break-even (PD falls as score rises)."""
    score, pd_ = np.asarray(score, float), np.asarray(pd_, float)
    ok = pd_ < breakeven
    if not ok.any():
        return float(np.inf)
    return float(score[ok].min())
