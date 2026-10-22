"""Leakage audit: every raw Bondora column, what happens to it, and why.

The rule is simple: a column may be a model feature only if its value was
known when the loan was approved. Anything written after that (payments,
balances, collection stages, the loan's current status, recoveries) would let
the model "see" the outcome. A test checks that every raw column is listed
here and that no model feature is built from a non-feature column.
"""
from __future__ import annotations

from collections import Counter

# category -> one-line reason shown in docs/LEAKAGE_AUDIT.md
CATEGORIES = {
    "feature": "Known at application; candidate model feature",
    "benchmark": "Lender's own risk view at listing; used only as a benchmark, never as a feature",
    "outcome": "Known only after origination; used only to build the default label or LGD",
    "key": "Key or date used for the split and eligibility window, not as a feature",
    "post_origination": "Written after origination (payments, balances, status, collections); dropped",
    "identifier_pii": "Identifier, free-text location or date of birth; dropped (no signal, privacy)",
    "fairness": "Protected characteristic or a close proxy; excluded on purpose",
    "redundant": "Known at application but redundant with, or derived from, a kept column; dropped",
    "exposure": "Fixed after application by investor funding; used only as the loan's exposure (EAD, profit), never as a feature",
}

# raw column -> (category, specific note)
COLUMN_AUDIT: dict[str, tuple[str, str]] = {
    "ReportAsOfEOD": ("key", "snapshot date (2018-08-25); defines the observation cut-off"),
    "LoanId": ("key", "loan key"),
    "LoanNumber": ("identifier_pii", "second loan identifier"),
    "ListedOnUTC": ("redundant", "listing timestamp; LoanDate is used instead"),
    "BiddingStartedOn": ("redundant", "process timestamp"),
    "BidsPortfolioManager": ("post_origination", "investor bids; driven by Bondora's own rating, so a leak of the benchmark"),
    "BidsApi": ("post_origination", "investor bids; reflect investors' view, not the applicant"),
    "BidsManual": ("post_origination", "investor bids; reflect investors' view, not the applicant"),
    "UserName": ("identifier_pii", "borrower user name"),
    "NewCreditCustomer": ("feature", "first loan with Bondora or repeat customer"),
    "LoanApplicationStartedDate": ("redundant", "process timestamp"),
    "LoanDate": ("key", "issue date; drives vintages, split and the 12-month window"),
    "ContractEndDate": ("post_origination", "actual end date; only known once the loan closes"),
    "FirstPaymentDate": ("redundant", "fixed by the schedule; implied by LoanDate"),
    "MaturityDate_Original": ("redundant", "implied by LoanDate and LoanDuration"),
    "MaturityDate_Last": ("post_origination", "changes when the loan is rescheduled"),
    "ApplicationSignedHour": ("feature", "hour the application was signed"),
    "ApplicationSignedWeekday": ("feature", "weekday the application was signed"),
    "VerificationType": ("feature", "how income was verified"),
    "LanguageCode": ("fairness", "language of the application; a proxy for ethnicity or national origin"),
    "Age": ("feature", "age at application (a protected characteristic in the UK, but permitted in credit risk assessment under the Equality Act's financial-services exception; flagged for review)"),
    "DateOfBirth": ("identifier_pii", "exact date of birth; Age is used instead"),
    "Gender": ("fairness", "sex is a protected characteristic"),
    "Country": ("feature", "lending market (EE, FI, ES, SK); a product and jurisdiction attribute"),
    "AppliedAmount": ("feature", "amount applied for"),
    "Amount": ("exposure", "amount actually lent, i.e. how much of the listing investors funded; funding follows Bondora's grade (Portfolio Manager bids), so it is not known at application and would leak the benchmark"),
    "Interest": ("benchmark", "price set by Bondora from its own rating; using it would piggy-back on the lender's model"),
    "LoanDuration": ("feature", "term in months"),
    "MonthlyPayment": ("redundant", "derived from Amount, LoanDuration and Interest, so it carries the lender's price"),
    "County": ("identifier_pii", "free-text location"),
    "City": ("identifier_pii", "free-text location"),
    "UseOfLoan": ("feature", "stated purpose"),
    "Education": ("feature", "education level"),
    "MaritalStatus": ("fairness", "marriage and civil partnership is a protected characteristic"),
    "NrOfDependants": ("feature", "number of dependants (stopped being collected mid-2017)"),
    "EmploymentStatus": ("feature", "employment status"),
    "EmploymentDurationCurrentEmployer": ("feature", "time with current employer"),
    "EmploymentPosition": ("redundant", "free-text job title, thousands of levels; OccupationArea is used"),
    "WorkExperience": ("feature", "total work experience (stopped being collected mid-2017)"),
    "OccupationArea": ("feature", "industry of employment"),
    "HomeOwnershipType": ("feature", "housing status"),
    "IncomeFromPrincipalEmployer": ("feature", "salary income"),
    "IncomeFromPension": ("fairness", "income component that proxies age; IncomeTotal is kept"),
    "IncomeFromFamilyAllowance": ("fairness", "income component that proxies family status; IncomeTotal is kept"),
    "IncomeFromSocialWelfare": ("redundant", "income component; IncomeTotal is kept"),
    "IncomeFromLeavePay": ("fairness", "parental-leave pay proxies pregnancy and maternity; IncomeTotal is kept"),
    "IncomeFromChildSupport": ("fairness", "income component that proxies family status; IncomeTotal is kept"),
    "IncomeOther": ("redundant", "income component; IncomeTotal is kept"),
    "IncomeTotal": ("feature", "total monthly income"),
    "ExistingLiabilities": ("feature", "number of existing liabilities"),
    "LiabilitiesTotal": ("feature", "total monthly liabilities"),
    "RefinanceLiabilities": ("feature", "number of liabilities being refinanced"),
    "DebtToIncome": ("feature", "debt-to-income (written as 0 from June 2017; treated as missing)"),
    "FreeCash": ("feature", "disposable income (written as 0 from June 2017; treated as missing)"),
    "MonthlyPaymentDay": ("feature", "chosen payment day of month"),
    "ActiveScheduleFirstPaymentReached": ("post_origination", "repayment progress"),
    "PlannedPrincipalTillDate": ("post_origination", "repayment progress"),
    "PlannedInterestTillDate": ("post_origination", "repayment progress"),
    "LastPaymentOn": ("post_origination", "repayment progress"),
    "CurrentDebtDaysPrimary": ("post_origination", "current arrears"),
    "DebtOccuredOn": ("post_origination", "current arrears"),
    "CurrentDebtDaysSecondary": ("post_origination", "current arrears"),
    "DebtOccuredOnForSecondary": ("post_origination", "current arrears"),
    "ExpectedLoss": ("post_origination", "computed by Bondora's current rating model, not necessarily the one at listing"),
    "LossGivenDefault": ("post_origination", "model output from the current rating model"),
    "ExpectedReturn": ("post_origination", "model output from the current rating model"),
    "ProbabilityOfDefault": ("post_origination", "model output from the current rating model; not a clean at-origination benchmark"),
    "DefaultDate": ("outcome", "date the loan defaulted; defines the label"),
    "PrincipalOverdueBySchedule": ("post_origination", "arrears"),
    "PlannedPrincipalPostDefault": ("post_origination", "post-default schedule"),
    "PlannedInterestPostDefault": ("post_origination", "post-default schedule"),
    "EAD1": ("outcome", "principal outstanding at default; used only for EAD and LGD"),
    "EAD2": ("post_origination", "alternative EAD measure; EAD1 is used"),
    "PrincipalRecovery": ("outcome", "principal recovered after default; used only for LGD"),
    "InterestRecovery": ("post_origination", "interest recovered; LGD is measured on principal only"),
    "RecoveryStage": ("post_origination", "collection stage"),
    "StageActiveSince": ("post_origination", "collection stage"),
    "ModelVersion": ("redundant", "version of Bondora's rating model; a proxy for issue date"),
    "Rating": ("benchmark", "Bondora's grade (AA best .. HR worst) issued at listing"),
    "EL_V0": ("post_origination", "expected loss under older model versions, filled only for some vintages"),
    "Rating_V0": ("post_origination", "grade under an older model version, filled only for some vintages"),
    "EL_V1": ("post_origination", "expected loss under older model versions"),
    "Rating_V1": ("post_origination", "grade under an older model version"),
    "Rating_V2": ("post_origination", "grade under an older model version"),
    "Status": ("post_origination", "current status (Current, Late, Repaid)"),
    "Restructured": ("post_origination", "restructured after issue"),
    "ActiveLateCategory": ("post_origination", "current arrears bucket"),
    "WorseLateCategory": ("post_origination", "worst arrears bucket so far"),
    "CreditScoreEsMicroL": ("feature", "Spanish bureau score at application (combined into bureau_score)"),
    "CreditScoreEsEquifaxRisk": ("feature", "Spanish bureau score at application (combined into bureau_score)"),
    "CreditScoreFiAsiakasTietoRiskGrade": ("feature", "Finnish bureau grade at application (combined into bureau_score)"),
    "CreditScoreEeMini": ("feature", "Estonian bureau score at application (combined into bureau_score)"),
    "PrincipalPaymentsMade": ("post_origination", "repayments"),
    "InterestAndPenaltyPaymentsMade": ("post_origination", "repayments"),
    "PrincipalWriteOffs": ("post_origination", "write-offs"),
    "InterestAndPenaltyWriteOffs": ("post_origination", "write-offs"),
    "PrincipalBalance": ("post_origination", "current balance"),
    "InterestAndPenaltyBalance": ("post_origination", "current balance"),
    "NoOfPreviousLoansBeforeLoan": ("feature", "number of earlier Bondora loans"),
    "AmountOfPreviousLoansBeforeLoan": ("feature", "value of earlier Bondora loans"),
    "PreviousRepaymentsBeforeLoan": ("feature", "amount repaid on earlier Bondora loans"),
    "PreviousEarlyRepaymentsBefoleLoan": ("redundant", "amount repaid early; the count is kept"),
    "PreviousEarlyRepaymentsCountBeforeLoan": ("feature", "number of early repayments on earlier loans"),
    "GracePeriodStart": ("post_origination", "payment holiday granted after issue"),
    "GracePeriodEnd": ("post_origination", "payment holiday granted after issue"),
    "NextPaymentDate": ("post_origination", "current schedule"),
    "NextPaymentNr": ("post_origination", "current schedule"),
    "NrOfScheduledPayments": ("post_origination", "current schedule; changes on rescheduling"),
    "ReScheduledOn": ("post_origination", "rescheduling date"),
    "PrincipalDebtServicingCost": ("post_origination", "collection costs"),
    "InterestAndPenaltyDebtServicingCost": ("post_origination", "collection costs"),
    "ActiveLateLastPaymentCategory": ("post_origination", "current arrears bucket"),
}

# Model features (column names in the cleaned `loans` table) and the raw
# columns each is built from.
NUMERIC_FEATURES: dict[str, tuple[str, ...]] = {
    "applied_amount": ("AppliedAmount",),
    "term_months": ("LoanDuration",),
    "age": ("Age",),
    "dependants": ("NrOfDependants",),
    "income_total": ("IncomeTotal",),
    "income_principal_employer": ("IncomeFromPrincipalEmployer",),
    "existing_liabilities": ("ExistingLiabilities",),
    "liabilities_total": ("LiabilitiesTotal",),
    "refinance_liabilities": ("RefinanceLiabilities",),
    "debt_to_income": ("DebtToIncome", "FreeCash"),
    "free_cash": ("FreeCash", "DebtToIncome"),
    "prev_loans_count": ("NoOfPreviousLoansBeforeLoan",),
    "prev_loans_amount": ("AmountOfPreviousLoansBeforeLoan",),
    "prev_repayments": ("PreviousRepaymentsBeforeLoan",),
    "prev_early_repayments_count": ("PreviousEarlyRepaymentsCountBeforeLoan",),
    "application_hour": ("ApplicationSignedHour",),
    "payment_day": ("MonthlyPaymentDay",),
    "applied_to_income": ("AppliedAmount", "IncomeTotal"),
}
CATEGORICAL_FEATURES: dict[str, tuple[str, ...]] = {
    "new_credit_customer": ("NewCreditCustomer",),
    "verification_type": ("VerificationType",),
    "country": ("Country",),
    "use_of_loan": ("UseOfLoan",),
    "education": ("Education",),
    "employment_status": ("EmploymentStatus",),
    "employment_duration": ("EmploymentDurationCurrentEmployer",),
    "work_experience": ("WorkExperience",),
    "occupation_area": ("OccupationArea",),
    "home_ownership": ("HomeOwnershipType",),
    "bureau_score": ("Country", "CreditScoreEeMini", "CreditScoreFiAsiakasTietoRiskGrade",
                     "CreditScoreEsMicroL", "CreditScoreEsEquifaxRisk"),
    "application_weekday": ("ApplicationSignedWeekday",),
}
FEATURES = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)

# Never allowed as model inputs, whatever the column list says.
BENCHMARK_COLUMNS = ("bondora_rating", "interest_rate")
OUTCOME_COLUMNS = ("default_date", "ead_at_default", "principal_recovery", "bad_12m", "horizon_end")

RATING_ORDER = ["AA", "A", "B", "C", "D", "E", "F", "HR"]


def check_feature_sources() -> None:
    """Raise if any model feature is built from a raw column not audited as a feature."""
    sources = {**NUMERIC_FEATURES, **CATEGORICAL_FEATURES}
    for feat, raws in sources.items():
        for raw in raws:
            cat = COLUMN_AUDIT.get(raw, ("missing", ""))[0]
            if cat != "feature":
                raise ValueError(f"feature {feat!r} uses raw column {raw!r} audited as {cat!r}")
    bad = set(FEATURES) & (set(BENCHMARK_COLUMNS) | set(OUTCOME_COLUMNS))
    if bad:
        raise ValueError(f"benchmark/outcome columns in the feature list: {bad}")


def audit_markdown() -> str:
    counts = Counter(c for c, _ in COLUMN_AUDIT.values())
    lines = [
        "# Leakage audit",
        "",
        "Generated by `credit_risk.features` (`make report`); do not edit by hand.",
        "",
        "A column can be a model feature only if its value was known when the loan "
        "was approved. Bondora's file mixes application data with fields written "
        "later (repayments, arrears, collection stage, current status, recoveries). "
        "Using any of those would leak the outcome into the model. Bondora's own grade "
        "and interest rate are known at listing, but they are the lender's model output, "
        "so they are kept aside as benchmarks the scorecard has to beat. The amount actually lent "
        "(`Amount`) is fixed only after investors have bid, and their bids follow Bondora's grade, "
        "so it is used as the loan's exposure but never as a feature; `AppliedAmount` is used instead.",
        "",
        f"All {len(COLUMN_AUDIT)} raw columns are classified below. "
        "`tests/test_leakage.py` fails if a raw column is missing from this list or if "
        "a model feature is built from a column not marked `feature`.",
        "",
        "| Category | Columns | Meaning |",
        "|---|---:|---|",
    ]
    for cat, meaning in CATEGORIES.items():
        lines.append(f"| `{cat}` | {counts.get(cat, 0)} | {meaning} |")
    lines += ["", "## Candidate model features", "",
              "The scorecard keeps a subset after IV, correlation and sign checks "
              "(see `reports/tables/iv.csv`); the challenger uses all of them.", "",
              "| Feature | Type | Built from |", "|---|---|---|"]
    for f, raws in NUMERIC_FEATURES.items():
        lines.append(f"| `{f}` | numeric | {', '.join(raws)} |")
    for f, raws in CATEGORICAL_FEATURES.items():
        lines.append(f"| `{f}` | categorical | {', '.join(raws)} |")
    lines += ["",
              "Two data-quality rules sit in `sql/02_loans_clean.sql`: from June 2017 Bondora "
              "writes 0 in both `DebtToIncome` and `FreeCash` (no longer collected), so a double "
              "zero becomes missing; and the four country-specific bureau scores are combined "
              "into one `bureau_score` category prefixed by country.",
              ""]
    for cat in CATEGORIES:
        cols = [(c, note) for c, (k, note) in COLUMN_AUDIT.items() if k == cat]
        if not cols:
            continue
        lines += [f"## `{cat}` ({len(cols)})", "", "| Column | Note |", "|---|---|"]
        lines += [f"| `{c}` | {note} |" for c, note in cols]
        lines.append("")
    return "\n".join(lines)
