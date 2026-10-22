"""WoE logistic-regression scorecard with points-to-double-odds scaling.

Steps, all on the training sample only:
  1. bin every candidate feature (woe.py) and compute its information value;
  2. keep features with IV >= IV_MIN;
  3. walk down the IV ranking and drop any feature whose WoE correlates above
     MAX_WOE_CORR with one already kept;
  4. fit an (unpenalised) logistic regression of bad on the WoE values;
  5. drop any feature whose coefficient has the wrong sign (with WoE defined as
     ln(good/bad), every coefficient on P(bad) should be negative) and refit.
Then scale to points: score = offset + factor * ln(odds good:bad), with
factor = PDO / ln 2 and offset chosen so that SCORE_BASE points = SCORE_BASE_ODDS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config, woe
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class Scorecard:
    binnings: dict[str, woe.Binning]
    selected: list[str]
    intercept: float
    coefs: dict[str, float]
    iv_table: pd.DataFrame
    selection_log: list[str]

    # ── scoring ──
    def woe_frame(self, df: pd.DataFrame, feats: list[str] | None = None) -> pd.DataFrame:
        feats = feats or self.selected
        return pd.DataFrame({f: self.binnings[f].transform(df[f]) for f in feats}, index=df.index)

    def log_odds_bad(self, df: pd.DataFrame) -> np.ndarray:
        w = self.woe_frame(df)
        return self.intercept + w.to_numpy() @ np.array([self.coefs[f] for f in self.selected])

    def pd(self, df: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self.log_odds_bad(df)))

    @property
    def factor(self) -> float:
        return config.SCORE_PDO / np.log(2)

    @property
    def offset(self) -> float:
        return config.SCORE_BASE - self.factor * np.log(config.SCORE_BASE_ODDS)

    def points_table(self) -> pd.DataFrame:
        """Integer points per bin; a loan's score is the sum of its bins' points."""
        k = len(self.selected)
        base = (self.offset - self.factor * self.intercept) / k
        rows = []
        for f in self.selected:
            t = self.binnings[f].table
            for _, r in t.iterrows():
                rows.append({"feature": f, "bin": r["bin"], "loans": int(r["n"]),
                             "bad_rate": r["bad_rate"], "woe": r["woe"],
                             "points": int(round(base - self.factor * self.coefs[f] * r["woe"]))})
            # bins never seen in training score at WoE 0
            rows.append({"feature": f, "bin": "(unseen / neutral)", "loans": 0, "bad_rate": np.nan,
                         "woe": 0.0, "points": int(round(base))})
        return pd.DataFrame(rows)

    def score(self, df: pd.DataFrame, neutral_features: tuple[str, ...] = ()) -> np.ndarray:
        """Integer scorecard points (higher = safer).

        `neutral_features` scores the listed features at their neutral (WoE 0)
        points for every loan; used only for the post-hoc diagnostic of fields
        the lender stopped collecting.
        """
        pts = self.points_table()
        total = np.zeros(len(df))
        for f in self.selected:
            sub = pts[pts["feature"] == f]
            lookup = dict(zip(sub["bin"], sub["points"]))
            neutral = lookup["(unseen / neutral)"]
            if f in neutral_features:
                total += neutral
                continue
            labels = self.binnings[f].labels(df[f])
            # a bin that exists in training but whose WoE was neutralised still maps via its label
            total += labels.map(lambda b: lookup.get(b, neutral)).to_numpy(float)
        return total


def fit(train: pd.DataFrame, y: np.ndarray) -> Scorecard:
    numeric, categorical = list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)
    bins = woe.fit(train, y, numeric, categorical, config.WOE_MAX_BINS,
                   config.WOE_MIN_BIN_SHARE, config.CAT_MIN_SHARE)
    iv = (pd.DataFrame({"feature": f, "iv": b.iv, "kind": b.kind, "bins": len(b.table)}
                       for f, b in bins.items())
          .sort_values("iv", ascending=False).reset_index(drop=True))
    log = []
    candidates = [f for f in iv["feature"] if bins[f].iv >= config.IV_MIN]
    log += [f"{f}: IV {bins[f].iv:.3f} < {config.IV_MIN}, dropped" for f in iv["feature"]
            if f not in candidates]
    W = pd.DataFrame({f: bins[f].transform(train[f]) for f in candidates}, index=train.index)
    corr = W.corr().abs()
    kept: list[str] = []
    for f in candidates:  # already in IV order
        clash = [k for k in kept if corr.loc[f, k] > config.MAX_WOE_CORR]
        if clash:
            log.append(f"{f}: |corr| {corr.loc[f, clash[0]]:.2f} with {clash[0]} (higher IV), dropped")
        else:
            kept.append(f)
    while True:
        lr = LogisticRegression(C=np.inf, max_iter=2000)
        lr.fit(W[kept].to_numpy(), y)
        coefs = dict(zip(kept, lr.coef_[0]))
        wrong = [f for f in kept if coefs[f] >= 0]
        if not wrong:
            break
        worst = max(wrong, key=lambda f: coefs[f])
        log.append(f"{worst}: coefficient {coefs[worst]:+.3f} has the wrong sign given the other features, dropped")
        kept.remove(worst)
    iv["selected"] = iv["feature"].isin(kept)
    return Scorecard(bins, kept, float(lr.intercept_[0]), coefs, iv, log)


@dataclass
class PlattCalibrator:
    """Maps a model's log-odds to a calibrated PD: logistic(a + b * logit). Fitted on validation."""
    a: float
    b: float

    @classmethod
    def fit(cls, logit: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        lr = LogisticRegression(C=np.inf).fit(np.asarray(logit).reshape(-1, 1), y)
        return cls(float(lr.intercept_[0]), float(lr.coef_[0, 0]))

    def __call__(self, logit: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a + self.b * np.asarray(logit))))
