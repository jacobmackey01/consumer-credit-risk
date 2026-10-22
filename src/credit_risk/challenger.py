"""Gradient-boosting challenger (scikit-learn HistGradientBoosting).

Same candidate features as the scorecard, raw rather than binned, with
categoricals handled natively. Only the number of boosting rounds is chosen,
from a three-value grid, on the validation sample; everything else is fixed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config, validation
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class Challenger:
    model: HistGradientBoostingClassifier
    categories: dict[str, list[str]]
    grid: pd.DataFrame

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return prepare(df, self.categories)

    def pd(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.frame(df))[:, 1]

    def log_odds_bad(self, df: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.pd(df), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


def prepare(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    out = df[list(NUMERIC_FEATURES)].astype(float).copy()
    for f in CATEGORICAL_FEATURES:
        out[f] = pd.Categorical(df[f].astype("string").astype(object), categories=categories[f])
    return out


def fit(train: pd.DataFrame, y_train: np.ndarray, valid: pd.DataFrame, y_valid: np.ndarray) -> Challenger:
    cats = {f: sorted(train[f].dropna().astype(str).unique()) for f in CATEGORICAL_FEATURES}
    Xt, Xv = prepare(train, cats), prepare(valid, cats)
    rows, models = [], {}
    for n_iter in config.GBM_ITER_GRID:
        m = HistGradientBoostingClassifier(
            learning_rate=config.GBM_LEARNING_RATE, max_iter=n_iter,
            max_leaf_nodes=config.GBM_MAX_LEAF_NODES, min_samples_leaf=config.GBM_MIN_SAMPLES_LEAF,
            l2_regularization=1.0, categorical_features="from_dtype", early_stopping=False,
            random_state=config.SEED)
        m.fit(Xt, y_train)
        rows.append({"max_iter": n_iter,
                     "train_gini": validation.gini(y_train, m.predict_proba(Xt)[:, 1]),
                     "valid_gini": validation.gini(y_valid, m.predict_proba(Xv)[:, 1])})
        models[n_iter] = m
    grid = pd.DataFrame(rows)
    best = int(grid.loc[grid["valid_gini"].idxmax(), "max_iter"])
    grid["chosen"] = grid["max_iter"] == best
    return Challenger(models[best], cats, grid)
