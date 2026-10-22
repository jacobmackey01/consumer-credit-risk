"""Build the DuckDB database by running sql/*.sql in order.

Run:  python -m credit_risk.db
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import config

SQL_FILES = sorted(config.SQL_DIR.glob("[0-9][0-9]_*.sql"))


def set_variables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"SET VARIABLE horizon_months = {int(config.DEFAULT_HORIZON_MONTHS)}")
    con.execute(f"SET VARIABLE lgd_min_months = {int(config.LGD_MIN_MONTHS_SINCE_DEFAULT)}")
    for name in ("SAMPLE_START", "TRAIN_END", "VALID_END"):
        value = getattr(config, name)
        pd.Timestamp(value)  # validates the date string before it reaches SQL
        con.execute(f"SET VARIABLE {name.lower()} = DATE '{value}'")


def build(raw_csv: Path | None = None, db_path: Path | None = None) -> Path:
    raw_csv = Path(raw_csv or config.RAW_DIR / config.CSV_NAME)
    db_path = Path(db_path or config.DB_PATH)
    if not raw_csv.exists():
        raise FileNotFoundError(f"{raw_csv} not found; run `make download` first")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with duckdb.connect(str(db_path)) as con:
        set_variables(con)
        for f in SQL_FILES:
            sql = f.read_text().replace("{raw_csv}", str(raw_csv).replace("'", "''"))
            con.execute(sql)
    return db_path


def connect(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path or config.DB_PATH), read_only=True)
    set_variables(con)
    return con


def table(name: str, db_path: Path | None = None) -> pd.DataFrame:
    with connect(db_path) as con:
        return con.execute(f"SELECT * FROM {name}").df()


def main() -> None:
    path = build()
    with connect(path) as con:
        for t in ("raw_loans", "loans", "model_sample"):
            n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            print(f"{t:>14}: {n:,} rows")
        print(con.execute(
            "SELECT split, count(*) AS loans, round(avg(bad_12m), 3) AS bad_rate, "
            "min(issue_date) AS first, max(issue_date) AS last "
            "FROM model_sample GROUP BY split ORDER BY first").df().to_string(index=False))


if __name__ == "__main__":
    main()
