"""Synthetic stand-in for Bondora's LoanData.csv, used by the tests and CI.

Same 112 columns as the real file, made-up values. Defaults are drawn from a
known logistic model of a few application fields, so the pipeline has real
signal to find. Mimics the June 2017 change where Bondora stopped collecting
several fields. No real borrower data is involved.

    python tests/fixtures/make_fixture.py out.csv [n_loans]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from credit_risk.features import COLUMN_AUDIT, RATING_ORDER  # noqa: E402

AS_OF = pd.Timestamp("2018-08-25")


def make(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = (AS_OF - pd.Timestamp("2013-06-01")).days
    issue = pd.Timestamp("2013-06-01") + pd.to_timedelta(np.sort(rng.integers(0, days, n)), unit="D")
    country = rng.choice(["EE", "FI", "ES", "SK"], n, p=[0.5, 0.25, 0.22, 0.03])
    income = np.round(rng.lognormal(6.8, 0.5, n), 0)
    liabilities = rng.poisson(2.5, n)
    prev_loans = rng.poisson(0.8, n)
    verification = rng.choice(["1", "2", "3", "4"], n, p=[0.3, 0.1, 0.2, 0.4])
    education = rng.choice(["1", "2", "3", "4", "5"], n)
    amount = np.round(rng.uniform(500, 10000, n), -1)
    term = rng.choice([12, 24, 36, 48, 60], n)
    age = rng.integers(18, 70, n)
    home = rng.choice([str(i) for i in range(1, 9)], n)
    emp = rng.choice(["3", "4", "5", "6"], n)
    occ = rng.choice([str(i) for i in range(1, 12)], n)

    # true default model (log-odds of default within ~12 months)
    z = (-1.0 + 1.2 * (country == "ES") + 0.6 * (country == "FI") + 1.5 * (country == "SK")
         + 0.25 * (liabilities - 2.5) - 0.5 * np.minimum(prev_loans, 3) - 0.6 * (verification == "4")
         - 0.0006 * (income - 900) + 0.2 * (education == "1") + rng.normal(0, 0.3, n))
    pd_true = 1 / (1 + np.exp(-z))
    defaulted = rng.random(n) < np.minimum(pd_true * 1.4, 0.95)
    lag = rng.gamma(2.0, 150, n).astype(int) + 60
    default_date = issue + pd.to_timedelta(lag, unit="D")
    observed = defaulted & (default_date <= AS_OF)
    grade_idx = np.clip(np.digitize(pd_true, [0.05, 0.1, 0.17, 0.25, 0.35, 0.45, 0.6]) + rng.integers(-1, 2, n), 0, 7)
    rating = np.array(RATING_ORDER)[grade_idx]
    interest = np.round(12 + 60 * pd_true + rng.normal(0, 4, n), 2)
    ead = np.round(amount * rng.uniform(0.8, 1.0, n), 2)
    months_since = np.clip(np.asarray((AS_OF - default_date).days, float) / 30.4, 0, None)
    recovery = np.round(ead * np.clip(0.01 * months_since + rng.normal(0, 0.05, n), 0, 1), 2)

    df = pd.DataFrame({c: "" for c in COLUMN_AUDIT}, index=range(n))
    fmt = lambda d: d.strftime("%Y-%m-%d")  # noqa: E731
    df["ReportAsOfEOD"] = fmt(AS_OF)
    df["LoanId"] = [f"L{i:06d}" for i in range(n)]
    df["LoanNumber"] = [str(100000 + i) for i in range(n)]
    df["UserName"] = [f"BO{i}" for i in range(n)]
    df["LoanDate"] = [fmt(d) for d in issue]
    df["ListedOnUTC"] = [fmt(d) + " 10:00:00" for d in issue]
    df["NewCreditCustomer"] = np.where(prev_loans == 0, "True", "False")
    df["ApplicationSignedHour"] = rng.integers(0, 24, n).astype(str)
    df["ApplicationSignedWeekday"] = rng.integers(1, 8, n).astype(str)
    df["VerificationType"] = verification
    df["LanguageCode"] = "1"
    df["Age"] = age.astype(str)
    df["Gender"] = rng.choice(["0", "1"], n)
    df["Country"] = country
    df["AppliedAmount"] = (amount * rng.choice([1.0, 1.0, 1.2], n)).round(2).astype(str)
    df["Amount"] = amount.astype(str)
    df["Interest"] = interest.astype(str)
    df["LoanDuration"] = term.astype(str)
    df["MonthlyPayment"] = np.round(amount / term * 1.2, 2).astype(str)
    df["UseOfLoan"] = rng.choice(["0", "2", "6", "7", "-1"], n)
    df["Education"] = education
    df["MaritalStatus"] = rng.choice(["1", "2", "3"], n)
    df["NrOfDependants"] = rng.choice(["0", "1", "2", "3", "10Plus"], n, p=[0.5, 0.2, 0.15, 0.1, 0.05])
    df["EmploymentStatus"] = emp
    df["EmploymentDurationCurrentEmployer"] = rng.choice(["UpTo1Year", "UpTo5Years", "MoreThan5Years"], n)
    df["WorkExperience"] = rng.choice(["2To5Years", "5To10Years", "MoreThan25Years"], n)
    df["OccupationArea"] = occ
    df["HomeOwnershipType"] = home
    df["IncomeFromPrincipalEmployer"] = np.round(income * 0.9, 0).astype(str)
    df["IncomeTotal"] = income.astype(str)
    df["ExistingLiabilities"] = liabilities.astype(str)
    df["LiabilitiesTotal"] = np.round(liabilities * rng.uniform(50, 150, n), 2).astype(str)
    df["RefinanceLiabilities"] = rng.poisson(0.3, n).astype(str)
    df["DebtToIncome"] = np.round(rng.uniform(1, 60, n), 2).astype(str)
    df["FreeCash"] = np.round(rng.uniform(1, 800, n), 2).astype(str)
    df["MonthlyPaymentDay"] = rng.integers(1, 29, n).astype(str)
    df["NoOfPreviousLoansBeforeLoan"] = prev_loans.astype(str)
    df["AmountOfPreviousLoansBeforeLoan"] = (prev_loans * 1500.0).astype(str)
    df["PreviousRepaymentsBeforeLoan"] = (prev_loans * rng.uniform(0, 1400, n)).round(2).astype(str)
    df["PreviousEarlyRepaymentsCountBeforeLoan"] = rng.poisson(0.2, n).astype(str)
    df["CreditScoreEeMini"] = np.where(country == "EE", rng.choice(["1000", "900", "800", "700"], n), "")
    df["CreditScoreFiAsiakasTietoRiskGrade"] = np.where(country == "FI", rng.choice(["RL1", "RL2", "RL3"], n), "")
    df["CreditScoreEsMicroL"] = np.where(country == "ES", rng.choice(["M1", "M3", "M5"], n), "")
    df["Rating"] = rating
    df["ModelVersion"] = "1"
    df["DefaultDate"] = [fmt(d) if o else "" for d, o in zip(default_date, observed)]
    df["EAD1"] = np.where(observed, ead.astype(str), "")
    df["PrincipalRecovery"] = np.where(observed, recovery.astype(str), "")
    df["InterestRecovery"] = np.where(observed, "0", "")
    # post-origination fields that would leak the outcome if used
    df["Status"] = np.where(observed, "Late", np.where(rng.random(n) < 0.5, "Repaid", "Current"))
    df["PrincipalBalance"] = np.where(observed, ead.astype(str), "0")
    df["WorseLateCategory"] = np.where(observed, "180+", "")

    # June 2017: fields stop being collected, as in the real file
    stopped = issue >= pd.Timestamp("2017-06-01")
    df.loc[stopped, ["DebtToIncome", "FreeCash"]] = "0"
    df.loc[stopped, ["WorkExperience", "NrOfDependants"]] = ""
    df.loc[stopped, ["EmploymentStatus", "OccupationArea"]] = "-1"
    return df


def write(path: Path, n: int = 4000, seed: int = 0) -> Path:
    make(n, seed).to_csv(path, index=False, quoting=1)  # quote every field, like Bondora
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1])
    write(out, int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
    print(f"wrote {out}")
