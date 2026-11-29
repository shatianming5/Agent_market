.PHONY: install install-full compile cli-help test check

install:
	pip install -c constraints.txt -r requirements-dev.txt

install-full:
	pip install -c constraints.txt -r requirements-full.txt

compile:
	python -m compileall -q src scripts tests

cli-help:
	PYTHONPATH=src python scripts/factor_lab.py --help

# tests/ holds only the 12 factor_lab test files on this branch.
test:
	PYTHONPATH=src pytest -q tests

check: compile cli-help test
