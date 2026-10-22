"""Paths, the pinned data snapshot, sample windows and the stated unit economics.

Every assumption that moves a headline number lives here, so it can be read
(and changed) in one place.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data"
RAW_DIR = Path(os.environ.get("CREDIT_RAW_DIR", DATA_DIR / "raw"))
DB_PATH = Path(os.environ.get("CREDIT_DB_PATH", DATA_DIR / "credit.duckdb"))
REPORT_DIR = Path(os.environ.get("CREDIT_REPORT_DIR", ROOT / "reports"))
DOCS_DIR = ROOT / "docs"

# ── data snapshot ────────────────────────────────────────────────────────────
# Bondora's own LoanData.zip, as captured by the Internet Archive on 2018-08-25.
# The live Bondora reports page has been offline ("being revamped") since the
# Go & Grow rebrand, so the archived copy of Bondora's file is the source.
SNAPSHOT_TIMESTAMP = "20180825044432"
SOURCE_URL = "https://www.bondora.com/marketing/media/LoanData.zip"
DOWNLOAD_URL = f"https://web.archive.org/web/{SNAPSHOT_TIMESTAMP}id_/{SOURCE_URL}"
ZIP_NAME = "LoanData_20180825.zip"
ZIP_SHA256 = "d04f79427a99f13d05fac216ffbb378d161ace31b67905d486549e753d2e8407"
CSV_NAME = "LoanData.csv"
EXPECTED_ROWS = 63_090

# ── default definition and samples ───────────────────────────────────────────
DEFAULT_HORIZON_MONTHS = 12        # bad = Bondora default event within 12 months of issue
SAMPLE_START = "2014-04-01"        # first quarter after the 2014 step change in bad rates
TRAIN_END = "2016-03-31"           # train:      2014-04-01 .. 2016-03-31
VALID_END = "2016-12-31"           # validation: 2016-04-01 .. 2016-12-31
# out-of-time test: 2017-01-01 .. (snapshot date - 12 months), i.e. the latest
# vintages with a complete 12-month window. Touched once, at the end.

# ── modelling choices (fixed up front, not searched) ─────────────────────────
SEED = 7
WOE_MAX_BINS = 10                  # starting quantile bins for numeric features
WOE_MIN_BIN_SHARE = 0.05           # every bin must hold >= 5% of the train sample
CAT_MIN_SHARE = 0.02               # categorical levels below 2% are pooled
IV_MIN = 0.02                      # features below this information value are dropped
MAX_WOE_CORR = 0.70                # of two WoE features above this |corr|, keep the higher IV
SCORE_BASE = 500                   # scorecard points at good:bad odds of 1:1 ...
SCORE_BASE_ODDS = 1.0
SCORE_PDO = 20                     # ... and +20 points doubles the odds
GBM_LEARNING_RATE = 0.05
GBM_ITER_GRID = (100, 200, 400)    # the only thing tuned on validation
GBM_MAX_LEAF_NODES = 15
GBM_MIN_SAMPLES_LEAF = 100
BOOTSTRAP_REPS = 1000

# ── unit economics for the cut-off analysis (one-year view per EUR lent) ─────
# A single-price personal loan: the lender earns APR on performing loans,
# pays funding and servicing on every loan, and loses LGD x EAD on defaults.
APR = 0.30                         # flat product price (Bondora's own prices are far higher)
FUNDING_COST = 0.06                # annual cost of funds
SERVICING_COST = 0.03              # annual servicing / acquisition cost, share of amount
# LGD and EAD are estimated from the data (see sql/06_lgd.sql); these are fallbacks
LGD_FALLBACK = 0.70
EAD_FACTOR_FALLBACK = 0.95
LGD_MIN_MONTHS_SINCE_DEFAULT = 36  # only mature workouts count towards LGD

SENSITIVITY = {
    "APR": (0.20, 0.25, 0.30, 0.35, 0.40),
    "FUNDING_COST": (0.03, 0.06, 0.09),
    "LGD": (0.55, 0.70, 0.85),
}
