# CritiQ v2 — main project. Targets are added as each build phase lands.
PY ?= python

.PHONY: install test lint data-check parse

install:
	$(PY) -m pip install -e .

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check critiq tests

data-check:
	$(PY) -m critiq.cli data check

parse:
	$(PY) -m critiq.cli parse --dataset all
