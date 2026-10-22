"""End to end on the synthetic fixture: SQL -> models -> report, in a temporary directory."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_full_pipeline_on_fixture(fixture_csv, tmp_path):
    env = {**os.environ, "CREDIT_RAW_DIR": str(fixture_csv.parent), "CREDIT_DB_PATH": str(tmp_path / "f.duckdb"),
           "CREDIT_REPORT_DIR": str(tmp_path / "reports"), "MPLBACKEND": "Agg"}
    for mod in ("credit_risk.db", "credit_risk.models", "credit_risk.report"):
        r = subprocess.run([sys.executable, "-m", mod], env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"{mod} failed:\n{r.stderr[-3000:]}"
    html = (tmp_path / "reports" / "report.html").read_text()
    assert "data:image/png;base64," in html and "<script" not in html
    assert (tmp_path / "FINDINGS.md").exists() and (tmp_path / "docs" / "LEAKAGE_AUDIT.md").exists()
    metrics = pd.read_csv(tmp_path / "reports" / "tables" / "metrics.csv")
    oot = metrics[metrics["sample"] == "oot"].set_index("ranking")
    # the fixture has a real signal, so both models should find it out of time
    assert oot.loc["WoE scorecard", "gini"] > 0.2
    assert oot.loc["Gradient boosting", "gini"] > 0.2
    pts = pd.read_csv(tmp_path / "reports" / "tables" / "scorecard_points.csv")
    assert len(pts) > 0
