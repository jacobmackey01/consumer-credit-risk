PYTHON ?= python3
PY := .venv/bin/python

.PHONY: all setup download db models report test clean

all: download db models report

setup:            ## virtualenv + pinned dependencies (Python 3.12+; override with PYTHON=python3.12)
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12+ needed (found " + sys.version.split()[0] + "); try: make setup PYTHON=python3.12")'
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

download:         ## fetch the pinned Bondora snapshot into data/raw/ and verify its checksum
	$(PY) scripts/download_data.py

db:               ## run sql/*.sql into data/credit.duckdb
	$(PY) -m credit_risk.db

models:           ## fit scorecard + challenger, pick the cut-off, score the OOT sample once
	$(PY) -m credit_risk.models

report:           ## figures, tables, reports/report.html, FINDINGS.md, docs/LEAKAGE_AUDIT.md
	$(PY) -m credit_risk.report

test:             ## unit tests + full pipeline on a synthetic fixture (no real data needed)
	$(PY) -m pytest -q

clean:
	rm -f data/credit.duckdb data/results.pkl
	rm -rf reports/figures reports/tables reports/report.html
