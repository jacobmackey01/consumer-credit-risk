"""Fit the scorecard and challenger, choose the cut-off, then test out of time once.

Run:  python -m credit_risk.models        (after `python -m credit_risk.db`)

Order of work, which is the point of the module:
  1. development  - fit both models on train; every choice (feature selection,
                    boosting rounds, PD calibration, the cut-off) uses train or
                    validation only;
  2. freeze       - the fitted objects and the chosen cut-off are stored;
  3. out-of-time  - `evaluate_oot` scores the 2017 vintages exactly once and
                    only reports. Nothing computed there feeds back into a choice.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import challenger as gbm
from . import config, db, features, scorecard, strategy, validation

RESULTS_PATH = config.DB_PATH.parent / "results.pkl"


def load_sample(db_path: Path | None = None) -> pd.DataFrame:
    df = db.table("model_sample", db_path)
    df["issue_date"] = pd.to_datetime(df["issue_date"])
    df["rating_rank"] = df["bondora_rating"].map({g: i for i, g in enumerate(features.RATING_ORDER)})
    return df.sort_values(["issue_date", "loan_id"]).reset_index(drop=True)


def economics_from_data(db_path: Path | None = None) -> tuple[strategy.Economics, dict]:
    est = db.table("lgd_estimate", db_path).iloc[0].to_dict()
    lgd = est["lgd"] if est["mature_defaults"] >= 200 and pd.notna(est["lgd"]) else config.LGD_FALLBACK
    ead = est["ead_factor"] if est["ead_defaults"] >= 200 and pd.notna(est["ead_factor"]) else config.EAD_FACTOR_FALLBACK
    est.update(lgd_used=float(lgd), ead_used=float(ead))
    return strategy.Economics(lgd=float(lgd), ead=float(ead)), est


def scorecard_logit_from_points(sc: scorecard.Scorecard, points: np.ndarray) -> np.ndarray:
    """Log-odds of bad implied by integer points (inverse of the scaling)."""
    return -(np.asarray(points, float) - sc.offset) / sc.factor


def develop(df: pd.DataFrame, econ: strategy.Economics) -> dict:
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    yt, yv = train["bad_12m"].to_numpy(int), valid["bad_12m"].to_numpy(int)

    sc = scorecard.fit(train, yt)
    gb = gbm.fit(train, yt, valid, yv)

    # PD calibration on validation: scorecard calibrated on its integer points so
    # that calibrated PD is exactly monotonic in the score the policy uses.
    sc_cal = scorecard.PlattCalibrator.fit(scorecard_logit_from_points(sc, sc.score(valid)), yv)
    gb_cal = scorecard.PlattCalibrator.fit(gb.log_odds_bad(valid), yv)

    def sc_pd(d):
        return sc_cal(scorecard_logit_from_points(sc, sc.score(d)))

    # cut-off: lowest score whose calibrated PD is below break-even, set on validation
    pts_v, pd_v = sc.score(valid), sc_pd(valid)
    cutoffs = {"base": strategy.score_threshold(pts_v, pd_v, econ.breakeven_pd)}
    sens = []
    for param, values in config.SENSITIVITY.items():
        for v in values:
            e = econ.with_(**{{"APR": "apr", "FUNDING_COST": "funding", "LGD": "lgd"}[param]: v})
            sens.append({"parameter": param, "value": v, "breakeven_pd": e.breakeven_pd,
                         "cutoff_score": strategy.score_threshold(pts_v, pd_v, e.breakeven_pd),
                         "econ": e})

    dev_metrics = {}
    for name, d, y in (("train", train, yt), ("valid", valid, yv)):
        dev_metrics[name] = {
            "scorecard": validation.summary(y, -sc.score(d), sc_pd(d)),
            "challenger": validation.summary(y, gb.pd(d), gb_cal(gb.log_odds_bad(d))),
            "bondora_rating": validation.summary(y[d["rating_rank"].notna().to_numpy()],
                                                 d["rating_rank"].dropna().to_numpy()),
            "interest_rate": validation.summary(y, d["interest_rate"].to_numpy()),
        }
    return {"scorecard": sc, "challenger": gb, "sc_cal": sc_cal, "gb_cal": gb_cal,
            "cutoffs": cutoffs, "sensitivity": sens, "dev_metrics": dev_metrics,
            "valid_cutoff_stats": strategy.apply_cutoff(cutoffs["base"], pts_v, yv,
                                                        valid["amount"].to_numpy(), econ)}


def evaluate_oot(df: pd.DataFrame, dev: dict, econ: strategy.Economics) -> dict:
    """The single out-of-time evaluation. Reports only; chooses nothing."""
    sc, gb, sc_cal, gb_cal = dev["scorecard"], dev["challenger"], dev["sc_cal"], dev["gb_cal"]
    train = df[df["split"] == "train"]
    oot = df[df["split"] == "oot"].copy()
    y = oot["bad_12m"].to_numpy(int)
    amount = oot["amount"].to_numpy(float)

    oot["sc_points"] = sc.score(oot)
    oot["sc_pd_raw"] = sc.pd(oot)
    oot["sc_pd"] = sc_cal(scorecard_logit_from_points(sc, oot["sc_points"]))
    oot["gb_pd_raw"] = gb.pd(oot)
    oot["gb_pd"] = gb_cal(gb.log_odds_bad(oot))
    # "fields collected" = the application still recorded DTI and free cash
    oot["regime"] = np.where(oot["debt_to_income"].notna(), "fields collected", "fields not collected")

    metrics = {
        "scorecard": validation.summary(y, -oot["sc_points"], oot["sc_pd"]),
        "challenger": validation.summary(y, oot["gb_pd"], oot["gb_pd"]),
        "bondora_rating": validation.summary(y, oot["rating_rank"].to_numpy()),
        "interest_rate": validation.summary(y, oot["interest_rate"].to_numpy()),
    }
    metrics["scorecard"]["brier_uncalibrated"] = validation.brier(y, oot["sc_pd_raw"])
    metrics["scorecard"]["mean_pd_uncalibrated"] = float(oot["sc_pd_raw"].mean())
    metrics["challenger"]["brier_uncalibrated"] = validation.brier(y, oot["gb_pd_raw"])
    metrics["challenger"]["mean_pd_uncalibrated"] = float(oot["gb_pd_raw"].mean())
    metrics["base_rate_brier"] = validation.brier(y, np.full(len(y), train["bad_12m"].mean()))

    boot = {
        "scorecard_vs_challenger": validation.bootstrap_gini_gap(
            y, -oot["sc_points"].to_numpy(), oot["gb_pd"].to_numpy(), config.BOOTSTRAP_REPS, config.SEED),
        "scorecard_vs_rating": validation.bootstrap_gini_gap(
            y, -oot["sc_points"].to_numpy(), oot["rating_rank"].to_numpy(), config.BOOTSTRAP_REPS, config.SEED + 1),
        "challenger_vs_rating": validation.bootstrap_gini_gap(
            y, oot["gb_pd"].to_numpy(), oot["rating_rank"].to_numpy(), config.BOOTSTRAP_REPS, config.SEED + 2),
    }

    calib = {"scorecard": validation.calibration_table(y, oot["sc_pd"]),
             "challenger": validation.calibration_table(y, oot["gb_pd"])}

    train_points = sc.score(train)
    valid = df[df["split"] == "valid"]
    stability = {
        "psi_scorecard_valid": validation.psi(train_points, sc.score(valid)),
        "psi_scorecard_oot": validation.psi(train_points, oot["sc_points"]),
        "psi_challenger_oot": validation.psi(gb.pd(train), oot["gb_pd_raw"]),
    }
    csi = pd.DataFrame([
        {"feature": f, "iv": sc.binnings[f].iv,
         "csi_valid": validation.csi(sc.binnings[f].labels(train[f]), sc.binnings[f].labels(valid[f])),
         "csi_oot": validation.csi(sc.binnings[f].labels(train[f]), sc.binnings[f].labels(oot[f]))}
        for f in sc.selected]).sort_values("csi_oot", ascending=False).reset_index(drop=True)

    # discrimination by month and by data-collection regime
    by_month = (oot.groupby(oot["issue_date"].dt.to_period("M"))
                .apply(lambda g: pd.Series({
                    "loans": len(g), "bad_rate": g["bad_12m"].mean(),
                    "mean_sc_pd": g["sc_pd"].mean(),
                    "gini_scorecard": validation.gini(g["bad_12m"], -g["sc_points"]),
                    "gini_challenger": validation.gini(g["bad_12m"], g["gb_pd"]),
                    "gini_rating": validation.gini(g["bad_12m"], g["rating_rank"])}), include_groups=False)
                .reset_index().rename(columns={"issue_date": "month"}))
    by_month["month"] = by_month["month"].astype(str)
    by_regime = (oot.groupby("regime")
                 .apply(lambda g: pd.Series({
                     "loans": len(g), "bad_rate": g["bad_12m"].mean(), "mean_sc_pd": g["sc_pd"].mean(),
                     "gini_scorecard": validation.gini(g["bad_12m"], -g["sc_points"]),
                     "gini_challenger": validation.gini(g["bad_12m"], g["gb_pd"]),
                     "gini_rating": validation.gini(g["bad_12m"], g["rating_rank"]),
                     "gini_interest": validation.gini(g["bad_12m"], g["interest_rate"])}), include_groups=False)
                 .reset_index())

    # Post-hoc diagnostic (not a model choice): from June 2017 Bondora stopped
    # collecting several fields and wrote -1 or blanks instead. Score those
    # loans with the affected scorecard features set to neutral points and see
    # how much ranking the as-is treatment cost.
    collected = oot["regime"] == "fields collected"
    affected = tuple(f for f in sc.selected
                     if (sc.binnings[f].labels(oot.loc[~collected, f]) != sc.binnings[f].labels(oot.loc[~collected, f]).mode()[0]).mean() < 0.01
                     and (sc.binnings[f].labels(oot.loc[collected, f]).value_counts(normalize=True).max() < 0.9))
    pts_neutral = oot["sc_points"].to_numpy(float).copy()
    pts_neutral[~collected.to_numpy()] = sc.score(oot.loc[~collected], neutral_features=affected)
    neutral_diag = {
        "affected_features": list(affected),
        "loans": int((~collected).sum()),
        # within the period every loan gets the same bin for these features, so
        # the effect is a constant points shift: ranking inside the period is
        # unchanged, only the level (and the ranking across periods) moves
        "points_shift": float((oot.loc[~collected, "sc_points"].to_numpy()
                               - pts_neutral[~collected.to_numpy()]).mean()),
        "gini_oot_as_is": validation.gini(y, -oot["sc_points"]),
        "gini_oot_neutralised": validation.gini(y, -pts_neutral),
    }

    # strategy: frontier for each ranking, and the frozen cut-off applied
    frontier = {
        "scorecard": strategy.cutoff_curve(oot["sc_points"], oot["sc_pd"], y, amount, econ),
        "challenger": strategy.cutoff_curve(-oot["gb_pd"], oot["gb_pd"], y, amount, econ),
        "bondora_rating": strategy.cutoff_curve(-oot["rating_rank"] - oot["interest_rate"] * 1e-3,
                                                oot["sc_pd"], y, amount, econ),
    }
    cut = dev["cutoffs"]["base"]
    applied = strategy.apply_cutoff(cut, oot["sc_points"], y, amount, econ)
    # same approval rate using Bondora's grade (ties broken by its interest rate)
    k = int(round(applied["approval_rate"] * len(oot)))
    rank = np.argsort(np.lexsort((oot["interest_rate"].to_numpy(), oot["rating_rank"].to_numpy())))
    rating_ok = rank < k
    prof = econ.profit(y, amount)
    applied_rating = {"approval_rate": float(rating_ok.mean()),
                      "bad_rate_approved": float(y[rating_ok].mean()),
                      "realised_profit": float(prof[rating_ok].sum()),
                      "realised_return": float(prof[rating_ok].sum() / amount[rating_ok].sum())}
    sens_rows = []
    for s in dev["sensitivity"]:
        a = strategy.apply_cutoff(s["cutoff_score"], oot["sc_points"], y, amount, s["econ"])
        sens_rows.append({"parameter": s["parameter"], "value": s["value"],
                          "breakeven_pd": s["breakeven_pd"], "cutoff_score": s["cutoff_score"],
                          "oot_approval_rate": a["approval_rate"],
                          "oot_bad_rate_approved": a["bad_rate_approved"],
                          "oot_return_approved": a["realised_return"],
                          "oot_return_approve_all": a["realised_profit_all"] / amount.sum()})
    mix = {sp: {"ee_share": float((d["country"] == "EE").mean()),
                "repeat_share": float(1 - d["new_credit_customer"].mean())}
           for sp, d in (("train", train), ("oot", oot))}
    return {"metrics": metrics, "bootstrap": boot, "mix": mix, "calibration": calib, "stability": stability,
            "csi": csi, "by_month": by_month, "by_regime": by_regime, "frontier": frontier,
            "cutoff_applied": applied, "cutoff_rating_same_rate": applied_rating,
            "sensitivity": pd.DataFrame(sens_rows), "neutral_diag": neutral_diag,
            "scores": oot[["loan_id", "issue_date", "bad_12m", "amount", "sc_points", "sc_pd",
                           "gb_pd", "rating_rank", "interest_rate", "regime"]]}


def run(db_path: Path | None = None) -> dict:
    features.check_feature_sources()
    df = load_sample(db_path)
    econ, lgd_info = economics_from_data(db_path)
    dev = develop(df, econ)          # every choice is made here
    oot = evaluate_oot(df, dev, econ)  # touched once, after the choices are frozen
    splits = (df.groupby("split").agg(loans=("loan_id", "size"), bad_rate=("bad_12m", "mean"),
                                      first=("issue_date", "min"), last=("issue_date", "max"))
              .reindex(["train", "valid", "oot"]).reset_index())
    return {"econ": econ, "lgd_info": lgd_info, "dev": dev, "oot": oot, "splits": splits}


def main() -> None:
    res = run()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("wb") as f:
        pickle.dump(res, f)
    m = res["oot"]["metrics"]
    for k in ("scorecard", "challenger", "bondora_rating", "interest_rate"):
        print(f"OOT {k:>15}: Gini {m[k]['gini']:.3f}  KS {m[k]['ks']:.3f}")
    print("selected:", res["dev"]["scorecard"].selected)
    print("cut-off:", res["dev"]["cutoffs"]["base"], res["oot"]["cutoff_applied"])


if __name__ == "__main__":
    main()
