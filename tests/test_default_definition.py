"""The 12-month default flag and the eligibility (right-censoring) window, tested through the SQL."""
import pandas as pd
from conftest import frame

AS_OF = "2018-08-25"


def outcome(rows_db, rows):
    con = rows_db(rows)
    return frame(con, "SELECT l.loan_id, o.* EXCLUDE (loan_id) FROM loans l JOIN loan_outcomes o USING (loan_id) "
                      "ORDER BY l.loan_id").set_index("loan_id")


def test_default_on_the_last_day_of_the_window_is_bad(rows_db):
    o = outcome(rows_db, [
        {"LoanId": "a", "LoanDate": "2016-01-15", "DefaultDate": "2017-01-15", "ReportAsOfEOD": AS_OF},
        {"LoanId": "b", "LoanDate": "2016-01-15", "DefaultDate": "2017-01-16", "ReportAsOfEOD": AS_OF},
        {"LoanId": "c", "LoanDate": "2016-01-15", "DefaultDate": "", "ReportAsOfEOD": AS_OF},
        {"LoanId": "d", "LoanDate": "2016-01-15", "DefaultDate": "2016-04-01", "ReportAsOfEOD": AS_OF},
    ])
    assert o.loc["a", "bad_12m"] == 1      # exactly 12 months: bad
    assert o.loc["b", "bad_12m"] == 0      # one day later: outside the window, good
    assert o.loc["c", "bad_12m"] == 0      # never defaulted
    assert o.loc["d", "bad_12m"] == 1


def test_month_end_issue_dates_do_not_overflow(rows_db):
    o = outcome(rows_db, [
        {"LoanId": "a", "LoanDate": "2016-02-29", "DefaultDate": "2017-02-28", "ReportAsOfEOD": AS_OF},
    ])
    assert str(o.loc["a", "horizon_end"])[:10] == "2017-02-28"
    assert o.loc["a", "bad_12m"] == 1


def test_eligibility_window_excludes_censored_loans(rows_db):
    o = outcome(rows_db, [
        {"LoanId": "edge", "LoanDate": "2017-08-25", "DefaultDate": "", "ReportAsOfEOD": AS_OF},
        {"LoanId": "late", "LoanDate": "2017-08-26", "DefaultDate": "", "ReportAsOfEOD": AS_OF},
        # defaulted quickly, but its window is still open: no label at all, not "bad"
        {"LoanId": "fast", "LoanDate": "2018-01-10", "DefaultDate": "2018-05-01", "ReportAsOfEOD": AS_OF},
    ])
    assert bool(o.loc["edge", "eligible"]) and o.loc["edge", "bad_12m"] == 0
    assert not bool(o.loc["late", "eligible"])
    assert pd.isna(o.loc["late", "bad_12m"])
    assert o.loc["fast", "split"] == "censored"
    assert pd.isna(o.loc["fast", "bad_12m"])


def test_split_boundaries(rows_db):
    o = outcome(rows_db, [
        {"LoanId": "pre", "LoanDate": "2014-03-31", "ReportAsOfEOD": AS_OF},
        {"LoanId": "tr0", "LoanDate": "2014-04-01", "ReportAsOfEOD": AS_OF},
        {"LoanId": "tr1", "LoanDate": "2016-03-31", "ReportAsOfEOD": AS_OF},
        {"LoanId": "va0", "LoanDate": "2016-04-01", "ReportAsOfEOD": AS_OF},
        {"LoanId": "va1", "LoanDate": "2016-12-31", "ReportAsOfEOD": AS_OF},
        {"LoanId": "oot", "LoanDate": "2017-01-01", "ReportAsOfEOD": AS_OF},
    ])
    assert o["split"].to_dict() == {"oot": "oot", "pre": "pre_sample", "tr0": "train", "tr1": "train",
                                    "va0": "valid", "va1": "valid"}


def test_model_sample_holds_only_labelled_loans(fixture_csv, tmp_path):
    from credit_risk import db
    con = db.connect(db.build(fixture_csv, tmp_path / "f.duckdb"))
    n_null, splits = con.execute(
        "SELECT count(*) FILTER (WHERE bad_12m IS NULL), list(DISTINCT split ORDER BY split) FROM model_sample").fetchone()
    assert n_null == 0
    assert splits == ["oot", "train", "valid"]
    # no loan in the sample has a window ending after the snapshot
    assert con.execute("SELECT count(*) FROM model_sample WHERE horizon_end > as_of_date").fetchone()[0] == 0
