# CritiQ v2 — main project. Run from critiq-main/.  (Windows: use `python -m critiq.cli ...` directly
# or install make, e.g. via Git Bash / Chocolatey.)
PY ?= python
CLI = $(PY) -m critiq.cli
STAGE ?= 1
JOBS ?= 1

.PHONY: install test test-all lint data-check parse calibrate features labels-fiu labels-priority \
        push-data pull-models experiments calculations research dashboard vendor notebooks

install:
	$(PY) -m pip install -e .

test:            ## fast tests (skips the slow end-to-end ones)
	$(PY) -m pytest -q -m "not slow"

test-all:        ## everything, including notebook execution and the research pipeline
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check critiq tests tools app research

data-check:
	$(CLI) data check

parse:
	$(CLI) parse --dataset all

calibrate:
	$(CLI) calibrate

features:
	$(CLI) features --dataset all

labels-fiu:      ## Phase 5: FIU process candidates for the team to label
	$(CLI) labels dump-fiu-processes

labels-priority: ## Phase 7: needs the RF (make pull-models first)
	$(CLI) labels priority --jobs -1

push-data:       ## make push-data STAGE=1  (or STAGE=2)
	$(CLI) hub push-data --stage $(STAGE)

pull-models:
	$(CLI) hub pull-models

experiments:
	$(CLI) experiment main_comparison --jobs $(JOBS)
	$(CLI) experiment ablations --jobs $(JOBS)
	$(CLI) experiment robustness --jobs $(JOBS)
	$(CLI) experiment api_consistency

calculations:
	$(CLI) calc all

research: experiments calculations   ## regenerates every table, figure and research/reports/SUMMARY.md

dashboard:
	$(CLI) dashboard

vendor:          ## copy critiq-colab/critiq_models into the vendored copy
	$(PY) tools/sync_vendor.py

notebooks:       ## regenerate the Colab notebooks from critiq-colab/tools/build_notebooks.py
	cd ../critiq-colab && $(PY) tools/build_notebooks.py
