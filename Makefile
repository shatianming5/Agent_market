.PHONY: install install-full compile cli-help test check

install:
	pip install -c constraints.txt -r requirements-dev.txt
	pip install --no-deps -e .

install-full:
	pip install -c constraints.txt -r requirements-full.txt
	pip install --no-deps -e .

compile:
	python -m compileall -q src scripts tests

cli-help:
	python scripts/factor_lab.py --help

# tests/ holds the factor_lab and factor_hub test files on this branch.
test:
	pytest -q tests

check: compile cli-help test
