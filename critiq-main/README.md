# CritiQ v2 — main project

CritiQ decides **which disk requests should go first**. Every 500 ms it looks at
who is using the disk (each *actor*: a host+disk in MSR traces, a process in FIU,
a volume in Alibaba), works out what kind of work each actor is doing, and gives
it a priority from P0 (most urgent) to P3 (background). The goal is lower tail
latency (P99) for latency-critical requests than the standard Linux schedulers,
without ever being more than 2% worse than the baseline.

This folder holds everything **except model training**: trace parsing, the disk
simulator, the seven runtime tiers, data preparation, experiments, results and
the dashboard. Training happens in Google Colab (`../critiq-colab/`) and the
trained models live on Hugging Face (see [HUGGINGFACE.md](HUGGINGFACE.md)).

## Build status

| Phase | What | Status |
|---|---|---|
| 1 | Skeleton, config, event schema, parsers, tests | done (MSR/FIU/Alibaba parsers tested on fixtures; waiting for real traces) |
| 2–12 | Simulator, schedulers, features, labels, models, tiers, dashboard, research | not started |

## Setup

```bash
cd critiq-main
python -m pip install -e .
python -m pytest -q
```

## Getting the data

Traces are **not** downloaded automatically. Run:

```bash
critiq data check
```

It lists what is missing and where to put it:

| Dataset | Official source | Put files in |
|---|---|---|
| MSR Cambridge | SNIA IOTTA repository (iotta.snia.org), "MSR Cambridge Traces" | `data/raw/msr/` (`*.csv` or `*.csv.gz`) |
| FIU | SNIA IOTTA repository, FIU traces | `data/raw/fiu/` (`*.blkparse`, optionally `.gz`) + README |
| Alibaba | linked from github.com/alibaba/block-traces | `data/raw/alibaba/` (`*.csv` or `*.csv.gz`) + README |

Never use unofficial mirrors.

## Parsing traces

```bash
critiq parse --dataset msr                     # every file in data/raw/msr
critiq parse --dataset alibaba --max-devices 50 --time-window 0:3600
critiq parse --dataset all
```

Each trace becomes three files in `data/processed/<dataset>/`:

* `<trace>.parquet` — one row per request in the unified schema (below), sorted by time;
* `<trace>_actor_map.csv` — actor id ↔ key, request counts, bytes, first/last time;
* `<trace>_meta.json` — row counts, malformed rows by reason, sort status,
  absolute start time, and the options used.

### Unified event schema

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

### How parsing handles bad or messy input

* Files are read in chunks (`parsing.chunk_rows`), so multi-GB traces fit in memory.
* Malformed rows (missing/extra fields, bad numbers, unknown op, size ≤ 0,
  negative time, negative offset) are skipped and counted by reason. If more than
  `parsing.max_malformed_fraction` (1%) are malformed, the parse **aborts** and
  deletes its partial output.
* Out-of-order rows are fixed if the disorder stays within one chunk boundary.
  Anything further out of order is counted as *unrepaired* and the trace is marked
  `globally_sorted: false`; re-run with a larger `--chunk-rows`.
* Timestamps become integer microseconds by floor division, then are shifted so the
  earliest request is at 0. Re-running on the same file gives byte-identical output.

### Format verification status

| Dataset | Format source | Verified on a real file? |
|---|---|---|
| MSR | documented CSV layout, FILETIME timestamps | not yet — no traces present |
| FIU | expected layout from the project spec | **no** — check a real file + README first |
| Alibaba | expected layout from the project spec; timestamp unit in `parsing.alibaba_timestamp_unit` | **no** — check the README first |

## Layout

```
critiq-main/
├── configs/default.yaml     all run settings (seeded, hashed into every run)
├── critiq/                  the Python package
│   ├── config.py            load + validate + hash the config
│   ├── schema.py            unified event schema
│   ├── parsers/             base.py (shared machinery), msr.py, fiu.py, alibaba.py
│   └── cli.py               `critiq` command
├── data/                    raw / processed / features / labels (git-ignored)
├── research/                experiments, calculations, results, reports
└── tests/                   pytest suite with tiny synthetic fixtures
```
