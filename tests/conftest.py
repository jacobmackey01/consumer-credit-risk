from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
import make_fixture  # noqa: E402

from credit_risk import db  # noqa: E402


@pytest.fixture(scope="session")
def fixture_csv(tmp_path_factory) -> Path:
    return make_fixture.write(tmp_path_factory.mktemp("raw") / "LoanData.csv")


def build_rows(tmp_path: Path, rows: list[dict]) -> duckdb.DuckDBPyConnection:
    """Build the database from a handful of hand-written loans (other columns blank)."""
    base = make_fixture.make(n=len(rows), seed=1)
    for i, r in enumerate(rows):
        for k, v in r.items():
            base.loc[i, k] = v
    csv = tmp_path / "rows.csv"
    base.to_csv(csv, index=False, quoting=1)
    path = db.build(csv, tmp_path / "rows.duckdb")
    return db.connect(path)


@pytest.fixture
def rows_db(tmp_path):
    def _make(rows):
        return build_rows(tmp_path, rows)
    return _make


def frame(con, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()
