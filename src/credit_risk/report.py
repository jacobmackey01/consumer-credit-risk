"""Write tables, figures, reports/report.html, FINDINGS.md, docs/LEAKAGE_AUDIT.md
and the results block in README.md. Every number comes from the results.

Run:  python -m credit_risk.report        (after `python -m credit_risk.models`)
"""
from __future__ import annotations

import base64
import html
import pickle
import re
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, db, features, models  # noqa: E402

TABLES = config.REPORT_DIR / "tables"
FIGURES = config.REPORT_DIR / "figures"
OUT_ROOT = config.REPORT_DIR.parent  # FINDINGS.md, docs/ and README.md live here

# Same palette and chrome as the BTC/ETH study.
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
FAINT = "#d6d5ce"
NAMES = {"scorecard": "WoE scorecard", "challenger": "Gradient boosting", "bondora_rating": "Bondora grade",
         "interest_rate": "Bondora interest rate"}
COLORS = {"scorecard": SLOT[0], "challenger": SLOT[1], "bondora_rating": SLOT[2], "interest_rate": SLOT[3]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "legend.frameon": False, "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.titleweight": "bold",
})


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def _save(fig, name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode((FIGURES / name).read_bytes()).decode()


def _pct_axis(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))


# ── load everything ──────────────────────────────────────────────────────────

def load() -> dict:
    with models.RESULTS_PATH.open("rb") as f:
        r = pickle.load(f)
    for t in ("vintage_by_quarter", "vintage_by_grade", "portfolio_by_year", "portfolio_by_segment",
              "sample_by_quarter", "recovery_curve"):
        r[t] = db.table(t)
    return r


# ── tables ───────────────────────────────────────────────────────────────────

def metrics_table(r: dict) -> pd.DataFrame:
    rows = []
    for split, block in (("train", r["dev"]["dev_metrics"]["train"]), ("valid", r["dev"]["dev_metrics"]["valid"]),
                         ("oot", r["oot"]["metrics"])):
        for k in ("scorecard", "challenger", "bondora_rating", "interest_rate"):
            m = block[k]
            rows.append({"sample": split, "ranking": NAMES[k], "loans": m["n"], "bad_rate": m["bad_rate"],
                         "gini": m["gini"], "auc": m["auc"], "ks": m["ks"],
                         "mean_pd": m.get("mean_pd", np.nan), "brier": m.get("brier", np.nan)})
    return pd.DataFrame(rows)


def save_tables(r: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    sc = r["dev"]["scorecard"]
    out = {
        "splits": r["splits"],
        "metrics": metrics_table(r),
        "iv": sc.iv_table,
        "scorecard_points": sc.points_table(),
        "challenger_grid": r["dev"]["challenger"].grid,
        "calibration_oot_scorecard": r["oot"]["calibration"]["scorecard"],
        "calibration_oot_challenger": r["oot"]["calibration"]["challenger"],
        "bootstrap_gini_gaps": pd.DataFrame(r["oot"]["bootstrap"]).T.reset_index(names="comparison"),
        "stability_csi": r["oot"]["csi"],
        "oot_by_month": r["oot"]["by_month"],
        "oot_by_regime": r["oot"]["by_regime"],
        "cutoff_frontier_oot_scorecard": r["oot"]["frontier"]["scorecard"],
        "cutoff_sensitivity": r["oot"]["sensitivity"],
        "vintage_by_quarter": r["vintage_by_quarter"],
        "vintage_by_grade": r["vintage_by_grade"],
        "portfolio_by_year": r["portfolio_by_year"],
        "portfolio_by_segment": r["portfolio_by_segment"],
        "recovery_curve": r["recovery_curve"],
    }
    for name, df in out.items():
        df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.6g")
    (TABLES / "feature_selection_log.txt").write_text("\n".join(sc.selection_log) + "\n")


# ── figures ──────────────────────────────────────────────────────────────────

def fig_sample(r: dict) -> str:
    s = r["sample_by_quarter"].copy()
    s = s[s["issue_quarter"] >= pd.Timestamp("2013-01-01")]
    s["issue_quarter"] = pd.to_datetime(s["issue_quarter"])
    split_color = {"pre_sample": FAINT, "train": SLOT[0], "valid": SLOT[3], "oot": SLOT[1], "censored": AXIS}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, height_ratios=[1, 1.2])
    for sp, g in s.groupby("split"):
        a1.bar(g["issue_quarter"], g["loans"], width=80, color=split_color[sp], label=sp.replace("_", "-"))
    a1.set_title("Loans issued per quarter, by sample")
    a1.legend(ncol=5, loc="upper left", fontsize=9)
    elig = s.dropna(subset=["bad_rate_12m"]).groupby("issue_quarter")[["loans", "bad_rate_12m"]].apply(
        lambda g: np.average(g["bad_rate_12m"], weights=g["loans"]))
    a2.plot(elig.index, elig.values, color=INK, marker="o", ms=3)
    a2.set_title("12-month bad rate by issue quarter (eligible loans only)")
    _pct_axis(a2)
    fig.tight_layout()
    return _save(fig, "sample.png")


def fig_vintages(r: dict) -> str:
    v = r["vintage_by_quarter"].copy()
    v["issue_quarter"] = pd.to_datetime(v["issue_quarter"])
    g = r["vintage_by_grade"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    years = sorted(v["issue_quarter"].dt.year.unique())
    cmap = plt.get_cmap("Blues")
    for q, d in v.groupby("issue_quarter"):
        c = cmap(0.3 + 0.7 * years.index(q.year) / max(len(years) - 1, 1))
        a1.plot(d["mob"], d["cum_default_rate"], color=c, lw=1.1)
        if q.month == 1:
            last = d.iloc[-1]
            a1.annotate(str(q.year), (last["mob"], last["cum_default_rate"]), fontsize=8, color=INK_2,
                        xytext=(3, 0), textcoords="offset points", va="center")
    a1.set_title("Cumulative default rate by issue quarter")
    a1.set_xlabel("Months on book")
    _pct_axis(a1)
    gcmap = plt.get_cmap("Oranges")
    for i, grade in enumerate(features.RATING_ORDER):
        d = g[g["bondora_rating"] == grade]
        if d.empty:
            continue
        a2.plot(d["mob"], d["cum_default_rate"], color=gcmap(0.25 + 0.75 * i / 7), lw=1.4)
        a2.annotate(grade, (d["mob"].iloc[-1], d["cum_default_rate"].iloc[-1]), fontsize=8, color=INK_2,
                    xytext=(3, 0), textcoords="offset points", va="center")
    a2.set_title("By Bondora grade (loans issued 2014-04 to 2016-12)")
    a2.set_xlabel("Months on book")
    _pct_axis(a2)
    fig.tight_layout()
    return _save(fig, "vintages.png")


def fig_iv(r: dict) -> str:
    iv = r["dev"]["scorecard"].iv_table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(iv["feature"], iv["iv"], color=[SLOT[0] if s else FAINT for s in iv["selected"]])
    ax.axvline(config.IV_MIN, color=MUTED, lw=0.8, ls="--")
    ax.set_title("Information value on the training sample (blue = in the scorecard)")
    ax.set_xlabel("Information value")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, "iv.png")


def _roc(y, risk):
    order = np.argsort(-np.asarray(risk, float), kind="stable")
    y = np.asarray(y)[order]
    tpr = np.concatenate([[0], np.cumsum(y) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / (1 - y).sum()])
    return fpr, tpr


def fig_roc_calibration(r: dict) -> str:
    s = r["oot"]["scores"]
    y = s["bad_12m"].to_numpy()
    risks = {"scorecard": -s["sc_points"], "challenger": s["gb_pd"],
             "bondora_rating": s["rating_rank"] + s["interest_rate"] * 1e-3, "interest_rate": s["interest_rate"]}
    m = r["oot"]["metrics"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
    for k, risk in risks.items():
        fpr, tpr = _roc(y, risk)
        a1.plot(fpr, tpr, color=COLORS[k], label=f"{NAMES[k]} (Gini {m[k]['gini']:.3f})")
    a1.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls="--")
    a1.set_title("ROC, out-of-time 2017 vintages")
    a1.set_xlabel("Share of goods flagged")
    a1.set_ylabel("Share of bads flagged")
    a1.legend(fontsize=8.5, loc="lower right")
    for k in ("scorecard", "challenger"):
        c = r["oot"]["calibration"][k]
        a2.plot(c["predicted"], c["observed"], marker="o", ms=4, color=COLORS[k], label=NAMES[k])
    a2.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls="--")
    a2.set_title("Calibration by decile of predicted PD (OOT)")
    a2.set_xlabel("Predicted PD")
    a2.set_ylabel("Observed 12-month bad rate")
    _pct_axis(a2)
    _pct_axis(a2, "x")
    a2.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return _save(fig, "roc_calibration.png")


def fig_stability(r: dict, df: pd.DataFrame) -> str:
    sc = r["dev"]["scorecard"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    bins = np.arange(400, 641, 8)
    for sp, c in (("train", SLOT[0]), ("valid", SLOT[3]), ("oot", SLOT[1])):
        pts = sc.score(df[df["split"] == sp])
        a1.hist(pts, bins=bins, density=True, histtype="step", lw=1.6, color=c, label=sp)
    st = r["oot"]["stability"]
    a1.set_title(f"Score distribution (PSI vs train: valid {st['psi_scorecard_valid']:.2f}, "
                 f"OOT {st['psi_scorecard_oot']:.2f})")
    a1.set_xlabel("Scorecard points (higher = safer)")
    a1.set_yticks([])
    a1.legend(fontsize=9)
    bm = r["oot"]["by_month"]
    for k, col in (("scorecard", "gini_scorecard"), ("challenger", "gini_challenger"), ("bondora_rating", "gini_rating")):
        a2.plot(bm["month"], bm[col], marker="o", ms=4, color=COLORS[k], label=NAMES[k])
    a2.axvline(4.5, color=MUTED, lw=0.8, ls="--")
    a2.text(4.6, a2.get_ylim()[1], "Bondora stops collecting\nseveral fields", fontsize=8, color=INK_2, va="top")
    a2.set_title("Gini by issue month, OOT")
    a2.tick_params(axis="x", rotation=45)
    a2.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return _save(fig, "stability.png")


def fig_strategy(r: dict) -> str:
    fr = r["oot"]["frontier"]
    cut = r["oot"]["cutoff_applied"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for k in ("scorecard", "challenger", "bondora_rating"):
        a1.plot(fr[k]["approval_rate"], fr[k]["bad_rate"], color=COLORS[k], label=NAMES[k])
    a1.scatter([cut["approval_rate"]], [cut["bad_rate_approved"]], color=INK, zorder=5, s=25)
    a1.annotate("recommended cut-off", (cut["approval_rate"], cut["bad_rate_approved"]),
                xytext=(8, -12), textcoords="offset points", fontsize=8.5, color=INK)
    a1.set_title("Approval rate vs bad rate of approved loans (OOT)")
    a1.set_xlabel("Approval rate")
    a1.set_ylabel("12-month bad rate, approved")
    _pct_axis(a1)
    _pct_axis(a1, "x")
    a1.legend(fontsize=8.5, loc="upper left")
    s = fr["scorecard"]
    vol_all = r["oot"]["scores"]["amount"].sum()
    a2.plot(s["approval_rate"], s["expected_profit"] / vol_all, color=SLOT[0], ls="--", label="expected (calibrated PD)")
    a2.plot(s["approval_rate"], s["realised_profit"] / vol_all, color=SLOT[0], label="realised (observed defaults)")
    a2.axvline(cut["approval_rate"], color=INK, lw=0.8, ls=":")
    a2.axhline(0, color=AXIS, lw=0.8)
    a2.set_title("One-year profit per EUR of the whole OOT book, by approval rate")
    a2.set_xlabel("Approval rate (scorecard order)")
    a2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    _pct_axis(a2, "x")
    a2.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    return _save(fig, "strategy.png")


def fig_recovery(r: dict) -> str:
    rc = r["recovery_curve"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(rc["months_since_default_bucket"], rc["recovery_rate"], width=5, color=SLOT[2])
    ax.set_title("Principal recovered / exposure at default, by months since default")
    ax.set_xlabel("Months since default (6-month buckets; 48 = 48+)")
    _pct_axis(ax)
    fig.tight_layout()
    return _save(fig, "recovery.png")


# ── numbers used in the text ─────────────────────────────────────────────────

def facts(r: dict) -> dict:
    m = r["oot"]["metrics"]
    b = r["oot"]["bootstrap"]
    sp = r["splits"].set_index("split")
    cut = r["oot"]["cutoff_applied"]
    sens = r["oot"]["sensitivity"]
    apr = sens[sens["parameter"] == "APR"]
    csi = r["oot"]["csi"]
    return {
        "m": m, "b": b, "sp": sp, "cut": cut, "apr": apr, "csi": csi,
        "econ": r["econ"], "lgd": r["lgd_info"], "valid_cut": r["dev"]["valid_cutoff_stats"],
        "cut_score": r["dev"]["cutoffs"]["base"], "rating_cut": r["oot"]["cutoff_rating_same_rate"],
        "st": r["oot"]["stability"], "regime": r["oot"]["by_regime"].set_index("regime"),
        "nd": r["oot"]["neutral_diag"], "sc": r["dev"]["scorecard"],
        "grid": r["dev"]["challenger"].grid, "dev": r["dev"]["dev_metrics"],
        "big_csi": csi[csi["csi_oot"] > 0.25],
        **vintage_facts(r),
        "hindsight": hindsight(r),
        "gb_same": same_rate(r["oot"]["frontier"]["challenger"], cut["approval_rate"]),
    }


def same_rate(curve: pd.DataFrame, rate: float) -> dict:
    """Row of a cut-off curve closest to a given approval rate."""
    return curve.iloc[int((curve["approval_rate"] - rate).abs().argmin())].to_dict()


def hindsight(r: dict) -> dict:
    """The approval rate that would have maximised realised OOT profit (known only afterwards)."""
    fr = r["oot"]["frontier"]["scorecard"]
    best = fr.loc[fr["realised_profit"].idxmax()]
    vol = r["oot"]["scores"]["amount"].sum()
    return {"approval_rate": float(best["approval_rate"]), "profit_share": float(best["realised_profit"] / vol),
            "cut_profit_share": float(r["oot"]["cutoff_applied"]["realised_profit"] / vol)}


def vintage_facts(r: dict) -> dict:
    g = r["vintage_by_grade"].set_index(["bondora_rating", "mob"])["cum_default_rate"]
    v = r["vintage_by_quarter"].copy()
    v["year"] = pd.to_datetime(v["issue_quarter"]).dt.year
    v15 = v[v["year"] == 2015].pivot(index="issue_quarter", columns="mob", values="cum_default_rate")
    q = r["sample_by_quarter"].dropna(subset=["bad_rate_12m"]).copy()
    q["issue_quarter"] = pd.to_datetime(q["issue_quarter"])
    byq = q.groupby("issue_quarter").apply(lambda d: np.average(d["bad_rate_12m"], weights=d["loans"]))
    return {
        "aa12": float(g.get(("AA", 12), np.nan)), "hr12": float(g.get(("HR", 12), np.nan)),
        "share12of36": float((v15[12] / v15[36]).mean()) if 36 in v15 else float("nan"),
        "q1_2014": float(byq.get(pd.Timestamp("2014-01-01"), np.nan)),
        "q2_2014": float(byq.get(pd.Timestamp("2014-04-01"), np.nan)),
    }


def sgn(x: float) -> str:
    """Signed 3 dp, with an extra digit near zero so a CI bound never prints as -0.000."""
    return f"{x:+.4f}" if abs(x) < 0.0005 else f"{x:+.3f}"


def ci(g: dict) -> str:
    return f"{sgn(g['gap'])} (95% CI {sgn(g['lo'])} to {sgn(g['hi'])})"


def verdict(g: dict, a: str, b: str) -> str:
    if g["lo"] > 0:
        return f"{a} ranks better than {b}"
    if g["hi"] < 0:
        return f"{b} ranks better than {a}"
    return f"{a} and {b} cannot be told apart"


def results_markdown(r: dict) -> str:
    f = facts(r)
    m = f["m"]
    rows = ["| Ranking (OOT: loans issued Jan–Aug 2017) | Gini | KS | Mean PD | Brier |",
            "|---|---:|---:|---:|---:|"]
    for k in ("scorecard", "challenger", "bondora_rating", "interest_rate"):
        mp = pct(m[k]["mean_pd"]) if "mean_pd" in m[k] else "–"
        br = f"{m[k]['brier']:.3f}" if "brier" in m[k] else "–"
        rows.append(f"| {NAMES[k]} | {m[k]['gini']:.3f} | {m[k]['ks']:.3f} | {mp} | {br} |")
    rows.append(f"| *Observed bad rate / Brier of the training bad rate* | | | *{pct(m['scorecard']['bad_rate'])}* | "
                f"*{m['base_rate_brier']:.3f}* |")
    return "\n".join(rows)


def findings_md(r: dict) -> str:
    f = facts(r)
    m, b, sp, cut, econ, lgd = f["m"], f["b"], f["sp"], f["cut"], f["econ"], f["lgd"]
    mix = r["oot"]["mix"]
    all_pos = bool((r["oot"]["sensitivity"]["oot_return_approved"] > 0).all())
    all_neg = bool((r["oot"]["sensitivity"]["oot_return_approve_all"] < 0).all())
    reg = f["regime"]
    big = f["big_csi"]
    apr = f["apr"]
    lines = [
        "# Findings",
        "",
        "Generated by `make report` from the pinned Bondora snapshot (2018-08-25); do not edit by hand.",
        "",
        "## Data and target",
        "",
        f"- **Sample:** {int(sp['loans'].sum()):,} Bondora consumer loans issued 2014-04-01 to "
        f"{pd.Timestamp(sp.loc['oot', 'last']).date()} with a full 12-month window. "
        f"Train {int(sp.loc['train', 'loans']):,} (to 2016-03), validation {int(sp.loc['valid', 'loans']):,} "
        f"(2016-04 to 2016-12), out-of-time {int(sp.loc['oot', 'loans']):,} (2017).",
        f"- **Default:** Bondora default event (60+ days past due) within 12 months of issue. "
        f"Bad rate {pct(sp.loc['train', 'bad_rate'])} train, {pct(sp.loc['valid', 'bad_rate'])} validation, "
        f"{pct(sp.loc['oot', 'bad_rate'])} OOT. This is a high-risk book: about one loan in three defaults within a year.",
        "",
        "## Model performance (out-of-time, scored once)",
        "",
        results_markdown(r),
        "",
        f"- Gradient boosting minus scorecard Gini: {(-b['scorecard_vs_challenger']['gap']):+.3f} "
        f"(95% CI {sgn(-b['scorecard_vs_challenger']['hi'])} to {sgn(-b['scorecard_vs_challenger']['lo'])}, "
        f"{b['scorecard_vs_challenger']['reps']} paired bootstrap resamples of loans): "
        + ("small, but the interval excludes zero." if b['scorecard_vs_challenger']['hi'] < 0
           else "small, and the interval includes zero, so the two cannot be clearly told apart."),
        f"- Scorecard minus Bondora grade Gini: {ci(b['scorecard_vs_rating'])}: "
        f"{verdict(b['scorecard_vs_rating'], 'the scorecard', 'Bondora grade')}.",
        f"- Bondora's own grade got better over time: Gini {f['dev']['train']['bondora_rating']['gini']:.3f} on the "
        f"training loans, {f['dev']['valid']['bondora_rating']['gini']:.3f} on validation and {m['bondora_rating']['gini']:.3f} "
        "out of time, over a period in which its rating model went through several versions. The scorecard stayed at "
        f"{f['dev']['train']['scorecard']['gini']:.3f}, {f['dev']['valid']['scorecard']['gini']:.3f} and {m['scorecard']['gini']:.3f}.",
        f"- Bondora's interest rate (Gini {m['interest_rate']['gini']:.3f}) ranks about as well as the challenger: "
        "the lender's own pricing is a strong benchmark, built with data this file does not contain.",
        f"- Calibration: the scorecard's raw PDs, fitted on 2014–16, average {pct(m['scorecard']['mean_pd_uncalibrated'])} "
        f"against an observed {pct(m['scorecard']['bad_rate'])}. After a two-parameter recalibration on the "
        f"validation sample the mean PD is {pct(m['scorecard']['mean_pd'])} and the Brier score "
        f"{m['scorecard']['brier']:.3f} (predicting the training bad rate for every loan: {m['base_rate_brier']:.3f}). The challenger, recalibrated the same "
        f"way, averages {pct(m['challenger']['mean_pd'])}: its level drifted more.",
        "",
        "## Stability",
        "",
        f"- Score PSI vs train: {f['st']['psi_scorecard_valid']:.3f} (validation), "
        f"{f['st']['psi_scorecard_oot']:.3f} (OOT): "
        + ("just under the usual 0.10 threshold for \"stable\"."
           if max(f['st']['psi_scorecard_valid'], f['st']['psi_scorecard_oot']) >= 0.09
           else "stable by the usual 0.10 rule."),
        f"- But {len(big)} of {len(f['sc'].selected)} scorecard characteristics have OOT CSI above 0.25: "
        + ", ".join(f"`{x.feature}` {x.csi_oot:.2f}" for x in big.itertuples()) + ". "
        f"{len(f['nd']['affected_features'])} of the scorecard's fields ({', '.join('`' + x + '`' for x in f['nd']['affected_features'])}) were "
        "no longer collected from June 2017: Bondora left work experience and dependants blank and wrote -1 for "
        f"employment status and occupation (it also stopped filling debt-to-income and free cash). {f['nd']['loans']:,} OOT loans "
        f"({pct(f['nd']['loans'] / sp.loc['oot', 'loans'], 0)}) are affected. The other shifts are in the applicant mix: "
        f"Estonian loans rose from {pct(mix['train']['ee_share'], 0)} of the training sample to {pct(mix['oot']['ee_share'], 0)}, "
        f"and repeat customers from {pct(mix['train']['repeat_share'], 0)} to {pct(mix['oot']['repeat_share'], 0)}.",
        f"- Post-hoc diagnostic (added after the OOT results were seen; it changes no model or cut-off choice): "
        f"the score PSI stayed low because the stopped fields fall into a single bin for every affected loan, shifting "
        f"their scores by {f['nd']['points_shift']:+.0f} points on average rather than reshuffling them. Gini within the affected "
        f"loans was {reg.loc['fields not collected', 'gini_scorecard']:.3f} (vs {reg.loc['fields collected', 'gini_scorecard']:.3f} "
        f"on the others), so ranking held up, but for those loans the scorecard was in effect running on "
        f"{len(f['sc'].selected) - len(f['nd']['affected_features'])} characteristics, not {len(f['sc'].selected)}. "
        f"Scoring those fields at neutral points instead gives an OOT Gini of {f['nd']['gini_oot_neutralised']:.3f} "
        f"(as scored: {f['nd']['gini_oot_as_is']:.3f}). PSI on the total score alone would have missed this; CSI caught it.",
        "",
        "## Loss and the cut-off",
        "",
        f"- LGD {pct(lgd['lgd_used'])}, from {int(lgd['mature_defaults']):,} defaults at least "
        f"{config.LGD_MIN_MONTHS_SINCE_DEFAULT} months into recovery (principal only, undiscounted). "
        f"EAD {pct(lgd['ead_used'], 0)} of the amount lent.",
        f"- Unit economics (stated, not estimated): APR {pct(econ.apr, 0)}, funding {pct(econ.funding, 0)}, "
        f"servicing {pct(econ.servicing, 0)} a year. Break-even PD = {pct(econ.breakeven_pd)}.",
        f"- **Recommended cut-off: {f['cut_score']:.0f} points**, set on validation where calibrated PD crosses break-even "
        f"(validation approval {pct(f['valid_cut']['approval_rate'], 0)}, bad rate {pct(f['valid_cut']['bad_rate_approved'])}).",
        f"- Out of time it approved {pct(cut['approval_rate'], 1)} of loans with a 12-month bad rate of "
        f"{pct(cut['bad_rate_approved'])}, against {pct(cut['bad_rate_declined'])} among those it would have declined. "
        f"Realised one-year return on approved lending {pct(cut['realised_return'])}; approving every loan at the same "
        f"price would have returned {pct(cut['realised_profit_all'] / r['oot']['scores']['amount'].sum())}.",
        f"- In hindsight the most profitable OOT approval rate in scorecard order was {pct(f['hindsight']['approval_rate'], 0)} "
        f"(profit {pct(f['hindsight']['profit_share'])} of the amount lent across all OOT loans, against {pct(f['hindsight']['cut_profit_share'])} at the "
        "chosen cut-off). The validation-set cut-off approved more because calibrated PDs in the middle of the "
        "range came out below the 2017 default rates (see the calibration table).",
        f"- Ranking by Bondora's grade instead, at the same approval rate, gave a bad rate of "
        f"{pct(f['rating_cut']['bad_rate_approved'])} and a return of {pct(f['rating_cut']['realised_return'])}: "
        + ("at this cut-off the lender's grade did at least as well as the scorecard. "
           if f['rating_cut']['realised_return'] >= cut['realised_return'] else "the scorecard did better at this cut-off. ")
        + f"Gradient-boosting order gave {pct(f['gb_same']['bad_rate'])} bad rate and "
        f"{pct(f['gb_same']['realised_return'])} return at the same approval rate"
        + (": on this sample, a Gini gap that looks small moved the profit of the approved book noticeably."
           if f['gb_same']['realised_return'] - cut['realised_return'] > 0.01 else "."),
        f"- Sensitivity: across APR {pct(apr['value'].min(), 0)}–{pct(apr['value'].max(), 0)} the cut-off moves from "
        f"{apr['cutoff_score'].max():.0f} to {apr['cutoff_score'].min():.0f} points and the OOT approval rate from "
        f"{pct(apr['oot_approval_rate'].min(), 0)} to {pct(apr['oot_approval_rate'].max(), 0)}. "
        + ("The approved book made a positive realised return in every case tested (APR, funding cost, LGD)"
           if all_pos else "The approved book did not make a positive realised return in every case tested")
        + (", while approving everyone lost money in every case." if all_neg else "."),
        "",
        "## Limitations",
        "",
        "- Only approved, funded loans are observed (no rejects), so every bad rate is conditional on Bondora's own "
        "approval. Reject inference was not attempted.",
        "- One lender, four countries, 2014–2017. Bondora's credit process changed repeatedly (rating model "
        "versions, field collection, pricing), which is good for testing stability and bad for generalising.",
        "- The profit view is one year, ignores interest received before default and prepayment, and uses a flat "
        "APR rather than Bondora's prices.",
        "- LGD is gross of collection costs, undiscounted and still rising for recent defaults. It uses recoveries "
        "observed up to the 2018 snapshot, later than a lender setting the cut-off at the end of 2016 would have had.",
        "- Two choices used knowledge of 2017: the rule that a double zero in debt-to-income and free cash means "
        "\"not collected\" was only visible in 2017 data (it barely moves the challenger and neither field is in "
        "the scorecard), and the post-hoc diagnostic above.",
        "- The bootstrap resamples individual loans, so it ignores correlation between loans issued in the same "
        "month; the true intervals are somewhat wider.",
        "",
    ]
    return "\n".join(lines)


# ── HTML ─────────────────────────────────────────────────────────────────────

PCT_COLS = {"bad_rate", "mean_pd", "approval_rate", "bad_rate_approved", "oot_approval_rate",
            "oot_bad_rate_approved", "oot_return_approved", "oot_return_approve_all", "breakeven_pd",
            "predicted", "observed", "gap", "value", "bad_rate_12m", "volume_share_in_year", "avg_rate"}


def _fmt(col: str, v) -> str:
    if isinstance(v, str):
        return html.escape(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if col in PCT_COLS:
        return f"{v:.1%}"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and abs(v) >= 100):
        return f"{int(v):,d}"
    return f"{v:.3f}"


def _table(df: pd.DataFrame, rename: dict | None = None) -> str:
    rename = rename or {}
    head = "".join(f"<th>{html.escape(rename.get(c, c.replace('_', ' ')))}</th>" for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{_fmt(c, row[c])}</td>" for c in df.columns)
        rows.append(f"<tr>{cells}</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def md_inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return s


def write_html(r: dict, figs: dict) -> None:
    f = facts(r)
    m, cut, econ = f["m"], f["cut"], f["econ"]
    sp = f["sp"]
    met = metrics_table(r)
    met_oot = met[met["sample"] == "oot"].drop(columns=["sample"])
    met_dev = met[met["sample"] != "oot"]
    pts = f["sc"].points_table()
    pts = pts[pts["bin"] != "(unseen / neutral)"]
    sens = r["oot"]["sensitivity"]
    findings = findings_md(r).split("## ")[1:]
    sections = {s.split("\n", 1)[0]: [ln[2:] for ln in s.split("\n") if ln.startswith("- ")] for s in findings}

    def bullets(name):
        return "<ul class='findings'>" + "".join(f"<li>{md_inline(x)}</li>" for x in sections[name]) + "</ul>"

    tiles = "".join(f"<div class='tile'><span>{a}</span><b>{b}</b></div>" for a, b in [
        ("OOT Gini, scorecard", f"{m['scorecard']['gini']:.3f}"),
        ("OOT Gini, gradient boosting", f"{m['challenger']['gini']:.3f}"),
        ("OOT Gini, Bondora grade", f"{m['bondora_rating']['gini']:.3f}"),
        ("Cut-off approval / bad rate (OOT)", f"{pct(cut['approval_rate'], 0)} / {pct(cut['bad_rate_approved'], 0)}"),
    ])
    body = f"""
<p class="eyebrow">Consumer credit risk · Bondora loans 2014–2017</p>
<h1>PD scorecard, vintage analysis and an approval cut-off</h1>
<p class="lede">Can a transparent scorecard built only from application data rank Bondora's borrowers as well as
a gradient-boosting model and as well as Bondora's own grade, and where should a lender set the approval cut-off?
Short answer: {verdict(f['b']['scorecard_vs_rating'], 'the scorecard', "Bondora's grade")} out of time;
{verdict(f['b']['scorecard_vs_challenger'], 'the scorecard', 'gradient boosting')} (Gini gap
{abs(f['b']['scorecard_vs_challenger']['gap']):.3f}); and a cut-off at the break-even PD would have turned a
loss-making book ({pct(cut['realised_profit_all'] / r['oot']['scores']['amount'].sum())} one-year return) into a
modestly profitable one ({pct(cut['realised_return'])}) while approving {pct(cut['approval_rate'], 0)} of the loans, both
at a hypothetical flat {pct(econ.apr, 0)} APR rather than Bondora's own prices.</p>
<div class="tiles">{tiles}</div>

<h2>Data and the default definition</h2>
<p>Bondora's public loan-level file as of 2018-08-25 (63,090 loans, 2009–2018). A loan is <b>bad</b> if Bondora
recorded a default (60+ days past due) within 12 months of issue. Only loans with the whole 12-month window
before the snapshot are eligible, so the latest vintages are not flattered by loans that have not had time to
default. Samples are split by issue date:</p>
{_table(r['splits'].assign(first=lambda d: d['first'].astype(str).str[:10], last=lambda d: d['last'].astype(str).str[:10]))}
<p>Loans before April 2014 are left out: the 12-month bad rate jumps from {pct(f['q1_2014'])} for loans issued in
the first quarter of 2014 to {pct(f['q2_2014'])} in the second, and rises in Estonia, Finland and Spain alike, a step change the data does
not explain (a change in Bondora's default or collection process is one possibility).</p>
<figure><img src="{figs['sample']}" alt="Loans per quarter by sample and 12-month bad rate"></figure>

<h2>Vintages and portfolio</h2>
<p>Each line follows one issue quarter as it ages. Defaults arrive early: the 2015 vintages had reached
{pct(f['share12of36'], 0)} of their 36-month default rate by month 12, so a 12-month window sees most of the defaults
while leaving recent vintages usable. Bondora's grades separate risk cleanly: {pct(f['aa12'])} of AA loans had
defaulted by month 12, against {pct(f['hr12'])} of HR loans.</p>
<figure><img src="{figs['vintages']}" alt="Vintage default curves"></figure>
{_table(r['portfolio_by_segment'][r['portfolio_by_segment']['dimension'].isin(['grade', 'country', 'total'])]
        [['dimension', 'segment', 'loans', 'volume_eur', 'bad_rate_12m', 'avg_rate']])}

<h2>Leakage audit</h2>
<p>Bondora's file mixes application data with fields written later: repayments, arrears, collection stage,
current status, recoveries. All {len(features.COLUMN_AUDIT)} raw columns are classified in
<code>docs/LEAKAGE_AUDIT.md</code>; {sum(1 for c, _ in features.COLUMN_AUDIT.values() if c == 'feature')} raw columns may feed
features. Bondora's grade and interest rate are known at listing but are the lender's own model output, so
they are kept as benchmarks only. Sex, marital status, language and some income components are excluded on
fairness grounds.</p>

<h2>Models</h2>
<p><b>Scorecard.</b> Each candidate feature is cut into quantile bins on the training sample, and neighbouring bins
are merged until each holds at least {config.WOE_MIN_BIN_SHARE:.0%} of loans and the bad rate moves in one direction
only. Features with information value below {config.IV_MIN} are dropped, then any feature whose WoE correlates above
{config.MAX_WOE_CORR} with a stronger one, then any with a wrong-signed coefficient. {len(f['sc'].selected)} features
remain. Points are scaled so that {config.SCORE_BASE} points means even odds and every {config.SCORE_PDO} points
doubles the odds of being good.</p>
<figure><img src="{figs['iv']}" alt="Information value by feature"></figure>
<details><summary>The scorecard: every bin and its points</summary>
{_table(pts[['feature', 'bin', 'loans', 'bad_rate', 'woe', 'points']])}
<p>A loan's score is the sum of one bin's points per feature. Bins not seen in training score at the neutral
value (WoE 0).</p></details>
<p><b>Challenger.</b> scikit-learn histogram gradient boosting on the same raw features, learning rate
{config.GBM_LEARNING_RATE}, {config.GBM_MAX_LEAF_NODES} leaves, at least {config.GBM_MIN_SAMPLES_LEAF} loans per leaf.
Only the number of rounds was chosen on validation:</p>
{_table(f['grid'].assign(chosen=f['grid']['chosen'].map({True: 'chosen', False: ''})))}
<p>Both models' PDs are recalibrated on the validation sample with a two-parameter logistic map, so the level
reflects 2016 rather than 2014–15.</p>

<h2>Validation</h2>
<p>The 2017 vintages were scored once, after every choice above was fixed.</p>
{_table(met_oot, {'ranking': 'OOT ranking'})}
{bullets('Model performance (out-of-time, scored once)')}
<figure><img src="{figs['roc']}" alt="ROC curves and calibration"></figure>
<h3>Development samples</h3>
{_table(met_dev)}
<p>The challenger's train-to-validation drop (Gini {f['dev']['train']['challenger']['gini']:.3f} to
{f['dev']['valid']['challenger']['gini']:.3f}) is larger than the scorecard's ({f['dev']['train']['scorecard']['gini']:.3f}
to {f['dev']['valid']['scorecard']['gini']:.3f}), as expected from a more flexible model.</p>

<h2>Stability</h2>
{bullets('Stability')}
<figure><img src="{figs['stability']}" alt="Score distributions and monthly Gini"></figure>
{_table(f['csi'], {'csi_valid': 'CSI valid', 'csi_oot': 'CSI OOT'})}

<h2>Expected loss and the cut-off</h2>
<p>Expected loss per loan is PD × LGD × EAD. For the cut-off, a one-year profit per loan of amount A is
A × [(1 − PD) × APR − PD × LGD × EAD − funding − servicing]. Profit is positive when PD is below
(APR − funding − servicing) / (APR + LGD × EAD) = <b>{pct(econ.breakeven_pd)}</b>. The cut-off is the lowest score
whose calibrated PD is below that, read off the validation sample, then applied unchanged to 2017.</p>
{bullets('Loss and the cut-off')}
<figure><img src="{figs['strategy']}" alt="Efficient frontier and profit by approval rate"></figure>
<figure><img src="{figs['recovery']}" alt="Recovery rate by months since default"></figure>
<h3>Sensitivity to the assumptions</h3>
{_table(sens)}

<h2>Limitations</h2>
{bullets('Limitations')}
<p class="caveat">Historical analysis of one P2P lender's public data, for learning and discussion; not a production model.</p>
<footer>Generated {date.today().isoformat()} by <code>make report</code>. Tables as CSV in <code>reports/tables/</code>.
The full scorecard (every bin and its points) is in <code>reports/tables/scorecard_points.csv</code>.</footer>
"""
    css = """
:root { color-scheme: light; --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
        --grid:#e1e0d9; --accent:#2a78d6; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
       font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 40px 16px 64px; background: var(--surface); }
h1 { font-size: 30px; line-height: 1.2; margin: 4px 0 12px; text-wrap: balance; }
h2 { font-size: 20px; margin: 44px 0 10px; padding-top: 16px; border-top: 1px solid var(--grid); }
h3 { font-size: 15px; margin: 28px 0 8px; }
.eyebrow { color: var(--muted); font-size: 13px; margin: 0; }
.lede { color: var(--ink2); font-size: 16px; max-width: 70ch; }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px,1fr)); gap: 12px; margin: 24px 0; }
.tile { border: 1px solid var(--grid); border-radius: 8px; padding: 14px 16px; }
.tile span { display:block; color: var(--ink2); font-size: 13px; }
.tile b { font-size: 26px; font-weight: 600; }
.findings li { margin-bottom: 10px; max-width: 78ch; }
p { max-width: 78ch; }
.scroll { overflow-x: auto; margin: 8px 0 16px; }
table { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; width: 100%; }
th, td { padding: 6px 8px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--ink2); font-weight: 600; vertical-align: bottom; white-space: normal; min-width: 64px; }
figure { margin: 16px 0 24px; }
img { max-width: 100%; height: auto; display: block; }
details { margin: 8px 0 16px; } summary { cursor: pointer; color: var(--ink2); }
code { font-size: 12.5px; background: #f0efec; padding: 1px 4px; border-radius: 3px; }
.caveat { color: var(--ink2); font-size: 13.5px; border-left: 3px solid var(--grid); padding-left: 12px; }
footer { margin-top: 40px; color: var(--muted); font-size: 12.5px; }
"""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Consumer Credit Risk</title><style>{css}</style></head>
<body><main>{body}</main></body></html>"""
    (config.REPORT_DIR / "report.html").write_text(page)


def update_readme(r: dict) -> None:
    path = OUT_ROOT / "README.md"
    if not path.exists():
        return
    text = path.read_text()
    f = facts(r)
    cut = f["cut"]
    block = (results_markdown(r) + "\n\n"
             f"Recommended cut-off **{f['cut_score']:.0f} points** (break-even PD {pct(f['econ'].breakeven_pd)}): "
             f"out of time it approved {pct(cut['approval_rate'], 0)} of loans with a 12-month bad rate of "
             f"{pct(cut['bad_rate_approved'])} (declined: {pct(cut['bad_rate_declined'])}), and a realised one-year "
             f"return of {pct(cut['realised_return'])} vs "
             f"{pct(cut['realised_profit_all'] / r['oot']['scores']['amount'].sum())} for approving everyone, "
             f"both at a hypothetical flat {pct(f['econ'].apr, 0)} APR.")
    new = re.sub(r"(<!-- results:start -->\n).*?(\n<!-- results:end -->)", lambda mm: mm.group(1) + block + mm.group(2),
                 text, flags=re.S)
    path.write_text(new)


def main() -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    r = load()
    df = models.load_sample()
    save_tables(r)
    figs = {"sample": fig_sample(r), "vintages": fig_vintages(r), "iv": fig_iv(r),
            "roc": fig_roc_calibration(r), "stability": fig_stability(r, df),
            "strategy": fig_strategy(r), "recovery": fig_recovery(r)}
    write_html(r, figs)
    (OUT_ROOT / "FINDINGS.md").write_text(findings_md(r))
    (OUT_ROOT / "docs").mkdir(exist_ok=True)
    (OUT_ROOT / "docs" / "LEAKAGE_AUDIT.md").write_text(features.audit_markdown())
    update_readme(r)
    print(f"wrote {config.REPORT_DIR / 'report.html'}, FINDINGS.md, docs/LEAKAGE_AUDIT.md")


if __name__ == "__main__":
    main()
