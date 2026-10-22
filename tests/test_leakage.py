"""The leakage drop-list: every raw column audited, no feature built from a post-origination field,
and scrambling every post-origination field changes nothing the model sees."""
import numpy as np
import pandas as pd
import pytest

from credit_risk import db, features


def test_every_raw_column_is_classified(fixture_csv):
    header = pd.read_csv(fixture_csv, nrows=0).columns
    assert set(header) == set(features.COLUMN_AUDIT)
    assert {c for c, _ in features.COLUMN_AUDIT.values()} <= set(features.CATEGORIES)


def test_features_only_use_feature_columns():
    features.check_feature_sources()


def test_known_leaky_columns_are_dropped():
    for col in ("Status", "PrincipalBalance", "PrincipalPaymentsMade", "LastPaymentOn", "WorseLateCategory",
                "ProbabilityOfDefault", "ExpectedLoss", "Restructured", "RecoveryStage", "BidsPortfolioManager"):
        assert features.COLUMN_AUDIT[col][0] == "post_origination", col
    for col in ("Rating", "Interest"):
        assert features.COLUMN_AUDIT[col][0] == "benchmark"
    # the amount lent is set by investor funding after listing, so it is exposure only
    assert features.COLUMN_AUDIT["Amount"][0] == "exposure"
    assert not set(features.FEATURES) & {"bondora_rating", "interest_rate", "bad_12m", "default_date"}


def test_check_catches_a_leaky_feature(monkeypatch):
    monkeypatch.setitem(features.NUMERIC_FEATURES, "balance", ("PrincipalBalance",))
    with pytest.raises(ValueError):
        features.check_feature_sources()


def test_scrambling_post_origination_columns_changes_no_feature(fixture_csv, tmp_path):
    raw = pd.read_csv(fixture_csv, dtype=str, keep_default_na=False)
    rng = np.random.default_rng(0)
    scrambled = raw.copy()
    for col, (cat, _) in features.COLUMN_AUDIT.items():
        if cat in ("post_origination", "identifier_pii", "redundant", "fairness"):
            scrambled[col] = rng.permutation(scrambled[col].to_numpy())
    p2 = tmp_path / "scrambled.csv"
    scrambled.to_csv(p2, index=False, quoting=1)
    cols = ", ".join(["loan_id"] + features.FEATURES)
    with db.connect(db.build(fixture_csv, tmp_path / "a.duckdb")) as a:
        fa = a.execute(f"SELECT {cols} FROM loans ORDER BY loan_id").df()
    with db.connect(db.build(p2, tmp_path / "b.duckdb")) as b:
        fb = b.execute(f"SELECT {cols} FROM loans ORDER BY loan_id").df()
    pd.testing.assert_frame_equal(fa, fb)
