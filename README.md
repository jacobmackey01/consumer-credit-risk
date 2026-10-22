# Consumer Credit Risk: PD Scorecard, Vintages and Cut-off Strategy

**Question:** using only what a lender knows at application, how well can a transparent scorecard rank consumer borrowers by their risk of default, how does it compare with a gradient-boosting model and with the lender's own grade, and where should the approval cut-off sit?

**Short answer:** on loans it never saw, the scorecard ranked about as well as Bondora's own grade. Gradient boosting was slightly better, by about 0.01 Gini: too small for the bootstrap to rule out chance, though it showed up in the profit of the approved book. At a hypothetical flat 30% APR, a cut-off at the break-even PD would have turned a book that lost money into one that made a modest return, while approving about two loans in five. The biggest lesson came from the stability checks: in mid-2017 the lender stopped collecting several application fields, and only the feature-level checks (CSI) caught it.

The full report is [`reports/report.html`](reports/report.html), a single self-contained file. Key numbers are in [`FINDINGS.md`](FINDINGS.md), tables as CSV in [`reports/tables/`](reports/tables/), and the column-by-column leakage audit in [`docs/LEAKAGE_AUDIT.md`](docs/LEAKAGE_AUDIT.md).

## Results (out-of-time: loans issued Jan–Aug 2017, scored once)

<!-- results:start -->
| Ranking (OOT: loans issued Jan–Aug 2017) | Gini | KS | Mean PD | Brier |
|---|---:|---:|---:|---:|
| WoE scorecard | 0.522 | 0.416 | 37.7% | 0.185 |
| Gradient boosting | 0.533 | 0.404 | 33.0% | 0.186 |
| Bondora grade | 0.511 | 0.403 | – | – |
| Bondora interest rate | 0.535 | 0.408 | – | – |
| *Observed bad rate / Brier of the training bad rate* | | | *37.5%* | *0.238* |

Recommended cut-off **551 points** (break-even PD 21.8%): out of time it approved 39% of loans with a 12-month bad rate of 18.3% (declined: 49.7%), and a realised one-year return of 3.1% vs -11.9% for approving everyone, both at a hypothetical flat 30% APR.
<!-- results:end -->

Gini = 2 × AUC − 1. For Bondora's grade and interest rate the "PD" columns are blank: they rank loans but do not predict a probability.

## Data

[Bondora](https://www.bondora.com) is an Estonian peer-to-peer consumer lender (Estonia, Finland, Spain, Slovakia). For years it published a loan-level file, `LoanData.zip`, on its public reports page, with no login, "to run your own portfolio analysis". That page has been offline since the Go & Grow rebrand, so `scripts/download_data.py` fetches Bondora's own file as captured by the Internet Archive on **2018-08-25** (63,090 loans issued 2009–2018), checks its SHA-256 and extracts it to `data/raw/` (git-ignored).

- **Terms.** Bondora published the file openly on its public reports page, recommending that people "use the datasets to run your own portfolio analysis", but under no named licence, and its website terms reserve copyright in the site's content. So this project treats the data as Bondora's: it is used only for non-commercial research and learning, it is not redistributed (the script fetches the archived copy at build time), personal fields (user name, date of birth, city) are never loaded into the model tables, and only aggregate results appear here. Credit: loan data © Bondora AS. If Bondora asks, the download script will be removed.
- **Why this snapshot.** Later archived copies of the file are truncated at 10 MB. This one is complete and leaves 2014–2017 vintages with a full 12-month window.

## How it works

```
scripts/download_data.py   pinned snapshot -> data/raw/ (checksum + SOURCE.json)
sql/                        DuckDB, run in order by credit_risk.db
  01_load_raw.sql           raw CSV, every column as text
  02_loans_clean.sql        typed loans table; only application fields, benchmarks and outcome fields survive
  03_model_sample.sql       default definition, 12-month eligibility window, chronological split
  04_vintage_curves.sql     cumulative default by months on book, per issue quarter and per grade
  05_portfolio_summary.sql  volume, mix (window shares) and bad rate by grade/term/purpose/country (GROUPING SETS)
  06_lgd.sql                recovery curve, LGD on mature workouts, EAD as a share of the amount lent
src/credit_risk/
  features.py               leakage audit: all 112 raw columns classified, with reasons
  woe.py                    monotonic WoE binning and information value
  scorecard.py              feature selection, logistic regression, points scaling, PD recalibration
  challenger.py             HistGradientBoosting challenger
  validation.py             Gini, KS, calibration, Brier, PSI, CSI, paired bootstrap
  strategy.py               expected loss, unit economics, cut-off frontier
  models.py                 develop on train/validation, freeze, score the OOT sample once
  report.py                 figures, CSV tables, report.html, FINDINGS.md, this README's results block
tests/                      default definition, eligibility window, leakage list, WoE monotonicity,
                            PSI, cut-off maths, and the whole pipeline on a synthetic fixture
```

**Design choices**

- **Default definition.** Bad = Bondora recorded a default (60+ days past due) within 12 months of issue. Only loans whose full 12-month window ends on or before the snapshot date are eligible; the rest are excluded rather than counted as good (right-censoring).
- **Chronological split.** Train 2014-04 to 2016-03, validation 2016-04 to 2016-12, out-of-time test 2017-01 to 2017-08 (the latest eligible vintages). Loans before 2014-04 are dropped: bad rates step up in Estonia, Finland and Spain alike in Q2 2014 for reasons the data does not explain.
- **No leakage.** Every raw column is classified (feature, benchmark, outcome, post-origination, identifier, fairness, redundant). Bondora's grade and interest rate are known at listing but are the lender's own model output, so they are benchmarks, never features. The amount actually lent is fixed only after investors bid (and their bids follow Bondora's grade), so it is used as exposure but never as a feature; the amount applied for is used instead.
- **Fairness.** Sex, marital status, application language and income components that proxy age or family status are excluded on purpose. Age was allowed (UK lenders may use it for risk assessment) but its information value was too low to enter the scorecard.
- **Fixed choices, not searched.** Binning rules, IV and correlation thresholds and the boosting settings are set in `config.py`. Only the number of boosting rounds (100/200/400) was tuned, on validation.
- **Calibration.** Both models' PDs are recalibrated on the validation sample (two-parameter logistic), which moves their level from 2014–15 to 2016.
- **Cut-off.** One-year profit per loan = A × [(1 − PD) × APR − PD × LGD × EAD − funding − servicing], with a flat 30% APR, 6% funding and 3% servicing (stated assumptions), and LGD and EAD estimated from Bondora's recoveries. The cut-off is the score where calibrated PD crosses break-even on validation; it is then applied unchanged to 2017.

## Limitations

- **Approved loans only.** Rejected applicants are not in the data, so every bad rate is conditional on Bondora's approval. Reject inference was not attempted; a real cut-off change would need it, or a controlled test.
- **One lender, changing process.** Bondora changed its rating model, pricing and the application fields it collected several times in 2014–2017. That makes a good stability test and a weak basis for generalising.
- **Simple economics.** One-year view, no interest before default, no prepayment, flat APR rather than Bondora's prices. LGD is undiscounted, gross of collection costs, and still rising for recent defaults.
- **The OOT sample was used once** for the headline numbers. After seeing it, one diagnostic was added (re-scoring the loans affected by the stopped fields at neutral points); it changes no model or cut-off choice and is labelled as post hoc.

## Reproduce

Requires Python 3.12 or newer (the pinned NumPy and SciPy need it). If `python3 --version` is older, install 3.12 from python.org or Homebrew (`brew install python@3.12`), or with [uv](https://docs.astral.sh/uv/) (`uv python install 3.12`), then run `make setup PYTHON=python3.12`.

```bash
make setup      # virtualenv + pinned dependencies
make all        # download (13 MB) -> DuckDB -> models -> report
make test       # unit tests and a full pipeline run on a synthetic fixture
```

`make all` takes about a minute after the download. The tests do not need the real data, which is what CI runs.

*Historical analysis of one lender's public data, for learning and discussion; not a production credit model.*
