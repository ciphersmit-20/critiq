# CritiQ v2 — main project

CritiQ decides **which disk requests should go first**. Every 500 ms it looks at who
is using the disk — each *actor*: a host+disk in MSR traces, a process in FIU, a volume
in Alibaba — works out what kind of work each actor is doing, and gives it a priority
from P0 (most urgent) to P3 (background). The goal is lower tail latency (P99) for
latency-critical requests than the standard Linux schedulers, while **never** being
more than 2% worse than plain BFQ in any robustness test.

This folder holds everything **except model training**: trace parsing, the disk
simulator, the seven runtime tiers, data preparation, experiments, results and the
dashboard. Training runs in Google Colab (`../critiq-colab/`); trained models live on
Hugging Face (links in [HUGGINGFACE.md](HUGGINGFACE.md)).

## The seven tiers (one cycle = 500 ms)

| Tier | Module | What it does |
|---|---|---|
| 1 Observer | `critiq/tier1_observer/` | 12 features per actor + 60 system statistics (incl. the class mix) |
| 2 Classifier | `critiq/tier2_classifier/` | Random Forest class per actor (via the inference client) + stabilizer |
| 3 Fingerprinter | `critiq/tier3_fingerprinter/` | beta-VAE fingerprint, OOD check (reconstruction error, Mahalanobis) |
| 4 Guard | `critiq/tier4_guard/` | chooses FULL / RF_ONLY / BYPASS with a logged reason |
| 5 Policy | `critiq/tier5_policy/` | MLP priorities (FULL) or a fixed class map (RF_ONLY) |
| 6 Actuator | `critiq/tier6_actuator/` | applies changed priorities to the simulated BFQ scheduler |
| 7 Feedback | `critiq/tier7_feedback/` | starvation promotion, latency records, unfamiliar-window buffer |

`critiq/pipeline.py` wires them together; `critiq/inference/` talks to the models either
through the Hugging Face Space (`remote`) or by running the same weights locally
(`hub_local`, used for full experiments).

## Setup

```bash
cd critiq-main
python -m pip install -e .
python -m pytest -q -m "not slow"
```

Windows has no `make` by default: every Makefile target is a single `python -m critiq.cli …`
command you can run directly (the `critiq` command also works once pip's Scripts folder is on PATH).

## The whole workflow, in order

Laptop steps use `critiq …` (this folder); Colab steps are the notebooks in `../critiq-colab/notebooks/`.

| # | Where | Command / notebook | Produces |
|---|---|---|---|
| 1 | laptop | `critiq data check` → download traces from the official sources into `data/raw/<dataset>/` | raw traces |
| 2 | laptop | `critiq parse --dataset all` | `data/processed/` (unified Parquet) |
| 3 | laptop | `critiq calibrate` | HDD model fitted to MSR; `research/results/tables/calibration` |
| 4 | laptop | `critiq baseline --dataset msr --trace web_0` | baseline P50/P95/P99 per scheduler |
| 5 | laptop | `critiq features --dataset all` | `data/features/*/..._actor.parquet` |
| 6 | laptop | `critiq labels dump-fiu-processes` → **the team fills `data/labels/fiu_process_map.csv`** | FIU class labels |
| 7 | laptop | set your HF username in `configs/default.yaml`; `export HF_TOKEN=…`; `critiq hub push-data --stage 1` | private dataset repo, stage 1 |
| 8 | Colab | `01_train_random_forest.ipynb` | `rf/` on the model repo |
| 9 | laptop | `critiq hub pull-models`, `critiq labels priority`, `critiq hub push-data --stage 2` | class mix stats, aux targets, priority labels |
| 10 | Colab | `02_train_beta_vae.ipynb`, `03_train_policy_mlp.ipynb`, `04_deploy_hf_space.ipynb` | `vae/`, `vae_plain/`, `mlp/`, the Space API |
| 11 | laptop | `critiq hub pull-models`; pin `huggingface.model_revision` to the commit | local weights |
| 12 | laptop | `critiq run --dataset fiu --trace <name> --duration-s 60` | one ad-hoc run |
| 13 | laptop | `make research` (or `critiq experiment all` then `critiq calc all`) | every table, figure and `research/reports/SUMMARY.md` |
| 14 | laptop | `streamlit run app/simulation_dashboard.py` | the one-page simulation view |

No GPU is needed anywhere: the models are small and train on Colab's free CPU runtime.

## Data acquisition

Traces are **not** downloaded automatically, and unofficial mirrors must not be used.

| Dataset | Official source | Put files in |
|---|---|---|
| MSR Cambridge | SNIA IOTTA repository (iotta.snia.org), "MSR Cambridge Traces" | `data/raw/msr/` (`*.csv` / `*.csv.gz`) |
| FIU | SNIA IOTTA repository, FIU traces | `data/raw/fiu/` (`*.blkparse`, optionally `.gz`) + README |
| Alibaba | linked from github.com/alibaba/block-traces | `data/raw/alibaba/` (`*.csv` / `*.csv.gz`) + README |

## Unified event schema (`critiq/schema.py`)

| column | type | meaning |
|---|---|---|
| ts_us | int64 | submit time in µs, first request = 0 |
| actor_id | int32 | dense id, in order of first appearance |
| actor_key | string | `web_0`, `pid:1234:httpd`, `vol:17` |
| op | int8 | 0 read, 1 write |
| offset_bytes | int64 | start offset |
| size_bytes | int32 | request size |
| proc_name | string | process name (FIU only, else "") |
| resp_us | float32 | recorded response time (MSR only, else NaN) |
| dataset | category | msr / fiu / alibaba |
| trace_name | category | file stem |

Parsing reads files in chunks, skips and counts malformed rows by reason, aborts above
1% malformed, repairs out-of-order rows across chunk boundaries, and gives byte-identical
output on re-runs. **FIU and Alibaba formats are implemented from the project spec and
marked `format_verified: false`** — check them against a real file and README first.

## Simulator (`critiq/sim/`)

HDD (seek ∝ √distance, rotation, transfer; sequential requests skip positioning) and SSD
(per-op base + bandwidth, parallel channels) device models; a discrete-event engine with
snapshot/restore (> 1M requests/minute); schedulers `noop`, `mq_deadline`, `kyber`, `bfq`
and `priority`, each documented as an approximation of Linux in its module docstring.
Parameters the spec does not fix are marked "assumed" in `configs/default.yaml`.

## Design choices worth knowing (documented in code)

* The MLP's per-actor input is the RF's **raw** class and confidence of that cycle — the
  same values the priority labels were built with; stabilized classes drive the class mix
  and the RF_ONLY map.
* BYPASS returns every actor to the default priority (P2), i.e. plain BFQ.
* Every scheduler in an experiment is evaluated on the same **reference class tags**
  (RF + stabilizer over a `noop` replay), so per-class comparisons are like for like.
* Each seed draws a different segment start inside the test period; bootstrap CIs
  resample whole segments.
* Ablation `no_vae` feeds the MLP a zero fingerprint and disables OOD checks; `plain_ae`
  swaps Tier 3 for the β = 0 model while the MLP stays the same.

## Layout

```
critiq-main/
├── configs/default.yaml      all settings (seeded, hashed into every run)
├── critiq/                   the package (tiers, simulator, parsers, labelling, hub, inference, pipeline, CLI)
├── app/simulation_dashboard.py
├── data/                     raw / processed / features / labels / models (git-ignored)
├── research/                 experiments, calculations, results, reports (see research/README.md)
├── tools/sync_vendor.py      keeps the vendored critiq_models identical to critiq-colab's
└── tests/                    pytest suite (tiny synthetic fixtures only)
```
