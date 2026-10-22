"""Weight-of-evidence binning and information value.

Convention: WoE = ln(share of goods in bin / share of bads in bin), so a
positive WoE means a safer-than-average bin. Numeric features start from
quantile bins and adjacent bins are merged until (a) every bin holds at least
`min_share` of the sample and (b) the bad rate moves in one direction only.
Monotonic bins are what make a scorecard explainable: "more X never lowers
your score". Missing values get their own bin when there are enough of them;
otherwise (and for anything unseen in training) the WoE is 0, i.e. the
portfolio average, which is the neutral choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MISSING = "__missing__"
OTHER = "__other__"
SMOOTH = 0.5  # added to good and bad counts so empty cells do not give inf


def woe_iv(goods: np.ndarray, bads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    goods = np.asarray(goods, float) + SMOOTH
    bads = np.asarray(bads, float) + SMOOTH
    pg, pb = goods / goods.sum(), bads / bads.sum()
    woe = np.log(pg / pb)
    return woe, (pg - pb) * woe


@dataclass
class Binning:
    feature: str
    kind: str                                   # "numeric" or "categorical"
    edges: list[float] = field(default_factory=list)          # numeric interior cut points
    groups: dict[str, str] = field(default_factory=dict)      # categorical level -> bin label
    woe: dict[str, float] = field(default_factory=dict)       # bin label -> WoE
    table: pd.DataFrame | None = None
    iv: float = 0.0
    direction: int = 0                          # +1: bad rate rises with x, -1: falls

    # ── assigning bins ──
    def labels(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            x = pd.to_numeric(x, errors="coerce")
            idx = np.searchsorted(np.asarray(self.edges, float), x.to_numpy(float), side="left")
            lab = pd.Series([self._interval(i) for i in idx], index=x.index, dtype=object)
            lab[x.isna()] = MISSING
            return lab
        s = x.astype(object).where(x.notna(), MISSING).astype(str)
        known = set(self.groups)
        # unseen levels pool with "other"; missingness never seen in training stays
        # its own (WoE-less, hence neutral) bin rather than borrowing "other"'s WoE
        return s.map(lambda v: self.groups[v] if v in known else (MISSING if v == MISSING else OTHER))

    def _interval(self, i: int) -> str:
        e = self.edges
        lo = "-inf" if i == 0 else f"{e[i - 1]:.6g}"
        hi = "inf" if i == len(e) else f"{e[i]:.6g}"
        return f"({lo}, {hi}]"

    def transform(self, x: pd.Series) -> np.ndarray:
        return self.labels(x).map(lambda b: self.woe.get(b, 0.0)).to_numpy(float)


def _table(labels: pd.Series, y: np.ndarray, order: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({"bin": labels.to_numpy(), "bad": y})
    t = df.groupby("bin", sort=False)["bad"].agg(n="size", bads="sum").reindex(order).fillna(0)
    t["goods"] = t["n"] - t["bads"]
    t["bad_rate"] = t["bads"] / t["n"].where(t["n"] > 0)
    t["woe"], t["iv"] = woe_iv(t["goods"].to_numpy(), t["bads"].to_numpy())
    return t.reset_index()


def monotonic_merge(edges: list[float], x: np.ndarray, y: np.ndarray,
                    min_count: int, direction: int) -> list[float]:
    """Remove cut points until bins are big enough and bad rates are monotonic."""
    edges = list(edges)
    while edges:
        idx = np.searchsorted(np.asarray(edges), x, side="left")
        k = len(edges) + 1
        n = np.bincount(idx, minlength=k).astype(float)
        b = np.bincount(idx, weights=y, minlength=k)
        rate = np.divide(b, n, out=np.full(k, np.nan), where=n > 0)
        # 1) smallest undersized bin merges with the neighbour whose bad rate is closer
        small = np.where(n < min_count)[0]
        if len(small):
            i = int(small[np.argmin(n[small])])
            if i == 0:
                drop = 0
            elif i == k - 1:
                drop = k - 2
            else:
                left = abs(rate[i] - rate[i - 1]) if n[i - 1] else np.inf
                right = abs(rate[i] - rate[i + 1]) if n[i + 1] else np.inf
                drop = i - 1 if left <= right else i
            edges.pop(drop)
            continue
        # 2) first adjacent pair that breaks the direction is merged
        diffs = np.diff(rate) * direction
        bad = np.where(diffs < 0)[0]
        if len(bad):
            edges.pop(int(bad[0]))
            continue
        break
    return edges


def fit_numeric(name: str, x: pd.Series, y: np.ndarray, max_bins: int, min_share: float) -> Binning:
    x = pd.to_numeric(x, errors="coerce")
    y = np.asarray(y, float)
    ok = x.notna().to_numpy()
    xv, yv = x.to_numpy(float)[ok], y[ok]
    n_total = len(y)
    min_count = max(int(np.ceil(min_share * n_total)), 1)
    if ok.sum() == 0 or np.unique(xv).size < 2:
        edges, direction = [], 1
    else:
        rho = spearmanr(xv, yv).statistic
        direction = 1 if (np.isnan(rho) or rho >= 0) else -1
        qs = np.unique(np.quantile(xv, np.linspace(0, 1, max_bins + 1)[1:-1]))
        edges = [float(q) for q in qs if q < xv.max()]
        edges = monotonic_merge(edges, xv, yv, min_count, direction)
    b = Binning(name, "numeric", edges=edges, direction=direction)
    labels = b.labels(x)
    order = [b._interval(i) for i in range(len(edges) + 1)]
    n_missing = int((~ok).sum())
    if n_missing:
        order.append(MISSING)
    t = _table(labels, y, order)
    # too few missing values to trust their own WoE -> neutral
    if n_missing and n_missing < max(50, int(0.01 * n_total)):
        t.loc[t["bin"] == MISSING, ["woe", "iv"]] = 0.0
    b.table, b.woe, b.iv = t, dict(zip(t["bin"], t["woe"])), float(t["iv"].sum())
    return b


def fit_categorical(name: str, x: pd.Series, y: np.ndarray, min_share: float) -> Binning:
    y = np.asarray(y, float)
    s = x.astype(object).where(x.notna(), MISSING).astype(str)
    share = s.value_counts(normalize=True)
    groups = {lvl: (lvl if share[lvl] >= min_share else OTHER) for lvl in share.index}
    groups[OTHER] = OTHER
    b = Binning(name, "categorical", groups=groups)
    labels = b.labels(x)
    present = labels.value_counts()
    order = list(present.index)
    t = _table(labels, y, order).sort_values("bad_rate").reset_index(drop=True)
    b.table, b.woe, b.iv = t, dict(zip(t["bin"], t["woe"])), float(t["iv"].sum())
    return b


def fit(df: pd.DataFrame, y: np.ndarray, numeric: list[str], categorical: list[str],
        max_bins: int, min_share: float, cat_min_share: float) -> dict[str, Binning]:
    out = {f: fit_numeric(f, df[f], y, max_bins, min_share) for f in numeric}
    out.update({f: fit_categorical(f, df[f], y, cat_min_share) for f in categorical})
    return out


def is_monotonic(b: Binning) -> bool:
    """True if non-missing WoE moves in one direction across numeric bins."""
    if b.kind != "numeric":
        return True
    w = b.table.loc[b.table["bin"] != MISSING, "woe"].to_numpy()
    d = np.diff(w)
    return bool(np.all(d <= 1e-12) or np.all(d >= -1e-12))
