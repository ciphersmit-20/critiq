# CritiQ v2 — Implementation Prompt for Claude Code (Colab + Hugging Face edition)

> How to use: create an empty folder `CritiQ/`, put this file in it, open Claude Code there, and say:
> "Read CRITIQ_V2_CLAUDE_CODE_PROMPT.md and build the project phase by phase. Stop after each phase, run its tests, and show me the results before continuing."

---

## 0. Your role and working rules

You are building the research codebase for **CritiQ v2**, a final-year major project (SIT Tumakuru, ISE, 2025–26) aimed at an IEEE-style publication. It must read like a research project: modular, reproducible, documented, with results and calculations kept separately from code.

Rules:

1. **Build in phases (Section 14).** After each phase: run tests, print a short summary, stop and wait.
2. **No placeholder code.** Everything written must work. Deliberately deferred parts (live Linux daemon) are explicit stubs raising `NotImplementedError("Track B: live mode")`.
3. **Never invent dataset formats.** Open a real sample file and README before writing each parser. If reality differs from this prompt, follow reality and tell me.
4. **No synthetic data in results.** Tiny synthetic fixtures only inside `tests/`.
5. **Ask when ambiguous** about anything that changes results (label mappings, weights, thresholds).
6. **Reproducible:** all randomness seeded from config; same config + data = same output.
7. **Type hints + docstrings** on all public code; use `logging`.
8. **Bounded memory:** traces are GBs; read in chunks.
9. **Secrets:** never hard-code Hugging Face tokens. Use env var `HF_TOKEN` locally and Colab `userdata.get("HF_TOKEN")` in notebooks.

---

## 1. What CritiQ v2 is

CritiQ assigns disk I/O priority to each **actor** (thread live; in traces: MSR host+disk, FIU process, Alibaba volume). Every **500 ms cycle** it runs seven tiers:

| Tier | Name | Job |
|---|---|---|
| 1 | Observer | Recent requests → 12 features per actor + 60 system statistics |
| 2 | Classifier | Random Forest → class 0–4 (latency-critical, interactive, throughput, maintenance, system) + confidence + margin, then a stabilizer |
| 3 | Fingerprinter | beta-VAE → 32-dim fingerprint + reconstruction error + cluster distance + predicted next P99 |
| 4 | Guard | Chooses mode FULL / RF-ONLY / BYPASS |
| 5 | Policy | MLP → priority P0–P3 per actor (FULL); fixed class map (RF-ONLY) |
| 6 | Actuator | Applies priorities (to the simulator in this phase) |
| 7 | Feedback | Latency records, starvation promotion, unfamiliar-window buffer |

Goal: lower **P99 latency for latency-critical I/O** than Linux schedulers under mixed workloads, and **never worse than baseline P99 + 2%** in any robustness test.

This build is **Track A: trace-driven simulation**. The live Linux daemon (Track B) is stubbed only.

---

## 2. The big architectural decision: where things run

```
                ┌──────────────────────────────┐
                │  critiq-main  (your laptop)  │
                │  parse → simulate → features │
                │  labels → experiments → UI   │
                └───────┬──────────────▲───────┘
         push datasets  │              │  model weights / API calls
                        ▼              │
        ┌──────────────────────────────┴───────────────┐
        │                Hugging Face                   │
        │  Dataset repo: critiq-v2-data (private)       │
        │  Model repo:   critiq-v2-models               │
        │  Space (API):  critiq-v2-api (FastAPI/Docker) │
        └───────▲──────────────────────────────┬───────┘
                │ load data                    │ push models
                │                              ▼
                ┌──────────────────────────────┐
                │ critiq-colab (Google Colab)  │
                │ 01 RF · 02 beta-VAE · 03 MLP │
                │ 04 deploy Space              │
                └──────────────────────────────┘
```

- **Only model training runs on Colab**, as `.ipynb` notebooks. Nothing else is a notebook.
- **Trained models live on Hugging Face** (model repo). A **Hugging Face Space** serves them as a REST API.
- **The main project contains no training code**; it only holds the Hugging Face links (config + `HUGGINGFACE.md`) and a client that calls the API.
- Data preparation that needs the simulator (features, VAE auxiliary targets, priority labels) runs locally in the main project and is **pushed to a private HF dataset repo**, which the notebooks read.
- **Training is strictly sequential, stage by stage, like the runtime pipeline: RF → beta-VAE → MLP.** Each stage consumes the previous stage's output: the VAE's input includes the RF class mix, and the MLP's input includes the RF class, RF confidence and the VAE fingerprint. The laptop and Colab alternate (Section 14).

### Two inference modes (important)

Calling a remote API once per 500 ms cycle is fine for demos, but full experiments replay tens of thousands of cycles, and free Spaces sleep and rate-limit. So the main project's inference client supports:

| Mode | How | Use for |
|---|---|---|
| `remote` | HTTP calls to the HF Space API | Dashboard demo, API validation runs |
| `hub_local` | Downloads the **same** weights from the HF model repo once and runs them locally | Full experiments (fast, deterministic) |

Both implement one interface. A consistency test (Phase 9) must show both modes produce identical decisions on a sample of cycles. If the API is unreachable during a run, the Guard falls back to RF-ONLY (if the RF is available locally) or BYPASS, and logs it.

---

## 3. Top-level layout

```
CritiQ/
├── CRITIQ_V2_CLAUDE_CODE_PROMPT.md
├── critiq-colab/              # model training + deployment only
└── critiq-main/               # simulation, tiers, dashboard, research outputs
```

### 3.1 `critiq-colab/`

```
critiq-colab/
├── README.md                          # how to open each notebook in Colab, secrets, order to run
├── notebooks/
│   ├── 01_train_random_forest.ipynb
│   ├── 02_train_beta_vae.ipynb
│   ├── 03_train_policy_mlp.ipynb
│   └── 04_deploy_hf_space.ipynb
├── critiq_models/                     # single source of truth for model code (no training loops)
│   ├── __init__.py
│   ├── architectures.py               # BetaVAE, PolicyMLP (torch nn.Module)
│   ├── feature_spec.py                # feature names/order: 12 actor, 60 system, 38 policy
│   └── io.py                          # save/load helpers (safetensors, skops, json configs)
├── hf_space/                          # uploaded to the HF Space by notebook 04
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── README.md                      # Space card (sdk: docker)
│   └── app/
│       ├── main.py                    # FastAPI app
│       ├── loader.py                  # pulls weights from the model repo at startup
│       └── schemas.py                 # pydantic request/response models
└── model_cards/
    └── critiq-v2-models.md            # model card template pushed with the weights
```

`critiq_models/` is copied into `hf_space/app/` at deploy time (notebook 04 does this) so training and serving use identical architectures.

### 3.2 `critiq-main/`

```
critiq-main/
├── README.md                          # plain-language overview + how to run everything
├── HUGGINGFACE.md                     # the links: dataset repo, model repo, Space URL, API docs
├── requirements.txt
├── Makefile
├── configs/
│   └── default.yaml
├── data/                              # git-ignored
│   ├── raw/{msr,fiu,alibaba}/
│   ├── processed/{msr,fiu,alibaba}/
│   ├── features/
│   └── labels/
├── critiq/
│   ├── __init__.py
│   ├── config.py
│   ├── schema.py
│   ├── parsers/        {base.py, msr.py, fiu.py, alibaba.py}
│   ├── tier1_observer/ {windows.py, actor_features.py, system_stats.py, observer.py}
│   ├── tier2_classifier/{classifier.py, stabilizer.py}          # calls inference client; no training
│   ├── tier3_fingerprinter/{fingerprinter.py}                    # calls inference client; no training
│   ├── tier4_guard/    {page_hinkley.py, diversity.py, guard.py}
│   ├── tier5_policy/   {policy.py}                               # MLP via client, or rule map
│   ├── tier6_actuator/ {sim_actuator.py, live_actuator.py}       # live = stub
│   ├── tier7_feedback/ {feedback.py}
│   ├── inference/      {client.py, remote.py, hub_local.py, contract.py}
│   ├── sim/            {device.py, calibrate.py, engine.py, schedulers/{base,noop,mq_deadline,kyber,bfq,priority}.py}
│   ├── labeling/       {fiu_process_map.py, behavior_rules.py, priority_labels.py, aux_targets.py}
│   ├── hub/            {push_data.py, pull_models.py}           # HF dataset push, model pull
│   ├── pipeline.py                                               # the 500 ms cycle loop wiring tiers 1–7
│   └── cli.py
├── app/
│   └── simulation_dashboard.py        # ONE-PAGE Streamlit simulation view
├── research/
│   ├── README.md                      # what each folder holds, how results were produced
│   ├── experiments/                   # experiment definitions (YAML), one per experiment
│   ├── calculations/                  # analysis scripts: stats, CIs, significance, tables
│   ├── results/
│   │   ├── runs/                      # raw per-run outputs (parquet + run metadata json)
│   │   ├── tables/                    # CSV + Markdown
│   │   ├── figures/                   # PNG + PDF, 300 dpi
│   │   └── model_reports/             # metrics JSON pulled from HF model repo
│   ├── logs/
│   └── reports/
│       ├── SUMMARY.md                 # headline findings, pass/fail per robustness test
│       └── experiment_log.md          # dated log of every run and config hash
└── tests/
    ├── fixtures/
    └── test_*.py
```

---

## 4. Configuration (`critiq-main/configs/default.yaml`)

```yaml
seed: 42
cycle_ms: 500

huggingface:
  dataset_repo: <hf-username>/critiq-v2-data      # private
  model_repo: <hf-username>/critiq-v2-models
  space_url: https://<hf-username>-critiq-v2-api.hf.space
  model_revision: main                             # pin a commit hash for final experiments
  inference_mode: hub_local                        # remote | hub_local
  request_timeout_s: 10
  max_retries: 3

paths:
  raw: data/raw
  processed: data/processed
  features: data/features
  labels: data/labels
  research: research

parsing:
  chunk_rows: 1000000
  max_malformed_fraction: 0.01

features:
  actor_window_s: 1.0
  min_requests_per_actor: 8
  seq_history: 8
  small_write_bytes: 16384
  system_windows: [16, 64, 256]
  size_hist_bins_log2: [12, 13, 14, 15, 16, 17, 18, 20]

classes: [latency_critical, interactive, throughput, maintenance, system]

split: {train: 0.70, val: 0.15, test: 0.15, holdout_dataset: alibaba}   # by time, never random

stabilizer: {consecutive_wins: 2, instant_switch_confidence: 0.8}

guard:
  cold_start_requests: 256
  entropy_bypass_bits: 0.3
  entropy_bypass_cycles: 5
  low_confidence: 0.6
  p0_share_limit: 0.6
  hysteresis_cycles: 3
  change_rf_only_cycles: 2
  page_hinkley: {delta: 0.005, threshold: 50.0, signals: [iops, mean_size_log2, read_share]}

rf_only_map: {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}

feedback: {max_wait_ms: 500, ood_buffer_size: 20000}

sim:
  device_profile: hdd
  hdd: {seek_ms_min: 0.5, seek_ms_max: 8.0, rotational_ms_avg: 4.17, transfer_mb_s: 120, sequential_threshold_bytes: 65536}
  ssd: {base_us_read: 80, base_us_write: 30, bandwidth_mb_s: 500, channels: 4}
  starvation_promote_ms: 500

cost:
  class_weights: {0: 0.40, 1: 0.25, 2: 0.15, 3: 0.10, 4: 0.10}
  starvation_penalty: 5.0
  horizon_cycles: 4
  label_pairs: 50000

eval:
  percentiles: [50, 95, 99]
  safety_tolerance: 0.02
  seeds: [42, 43, 44, 45, 46]
  bootstrap_resamples: 2000
```

Training hyperparameters live in the notebooks' first config cell (Section 8), not here.

---

## 5. Unified event schema (`critiq/schema.py`)

Parquet columns, sorted by `ts_us`:

| column | dtype | meaning | unknown |
|---|---|---|---|
| ts_us | int64 | submit time µs, rebased to 0 | required |
| actor_id | int32 | dense id | required |
| actor_key | string | e.g. "web_0", "pid:1234:httpd", "vol:17" | required |
| op | int8 | 0 read, 1 write | required |
| offset_bytes | int64 | start offset | required |
| size_bytes | int32 | size | required |
| proc_name | string | process name | "" |
| resp_us | float32 | recorded response time | NaN |
| dataset | category | msr/fiu/alibaba | required |
| trace_name | category | file stem | required |

Plus `actor_map.csv` per trace.

---

## 6. Parsers (`critiq/parsers/`)

Shared behavior: chunked reads, skip + count malformed rows (missing fields, size ≤ 0, negative time), abort with report above `max_malformed_fraction`, sort within chunk, log cross-chunk disorder, incremental Parquet writes.

- **MSR**: CSV, no header: `Timestamp, Hostname, DiskNumber, Type, Offset, Size, ResponseTime`. Timestamp/ResponseTime are 100 ns ticks → ÷10 for µs. actor_key = `{Hostname}_{DiskNumber}`.
- **FIU**: expected `timestamp_ns pid process lba size_blocks op major minor [hash]`; ns ÷1000; LBA and size × 512; actor_key `pid:{pid}:{process}`. Verify first.
- **Alibaba**: expected `device_id, opcode, offset, length, timestamp`; confirm unit/order from README; actor_key `vol:{device_id}`; support `--max-devices` and `--time-window` subsetting.

Tests: 20-line fixture per format with hand-computed expected output; byte-identical reruns; abort on 5% corruption.

---

## 7. Tier 1 — Observer (`critiq/tier1_observer/`)

Replays events in trace time; at each cycle end emits:

**Per-actor features (12)** for actors with ≥ `min_requests_per_actor` requests in last `actor_window_s`:

| # | name | definition |
|---|---|---|
| 1 | read_ratio | reads / requests |
| 2 | mean_size_log2 | log2(mean size) |
| 3 | size_cv | std/mean of size |
| 4 | seq_score | last 8 requests: fraction with offset == prev.offset + prev.size |
| 5 | gap_mean_us | mean inter-arrival |
| 6 | gap_cv | std/mean inter-arrival |
| 7 | iops | requests/s |
| 8 | mbps | MB/s |
| 9 | small_write_share | writes ≤ 16 KB / requests |
| 10 | offset_spread | (max−min offset) / device span seen |
| 11 | queue_depth | simulator queue depth at cycle end |
| 12 | time_of_day | seconds since midnight / 86400 (0 if unknown; document per dataset) |

**System statistics (60)** = 20 per window × windows {16, 64, 256 requests}:
- 8-bin size histogram (fractions)
- read_share, mean seq_score, log1p(gap_mean_us), gap_cv, iops, log1p(mbps), mean queue_depth
- **class mix (5):** fraction of the window's requests whose actor currently holds each RF class (0–4), using the **stabilized Tier 2 class the actor had when the request arrived**

The class mix is what makes the Fingerprinter a genuine second stage: it summarizes *who* is on the disk (from the RF) together with *how* the disk is being used. It therefore depends on a trained RF, so system statistics are computed only **after** the RF exists (Section 10.3). Before any classes exist (cold start), the class mix is all zeros and the Guard is in RF_ONLY anyway.

Feature order is defined once in `critiq_models/feature_spec.py`; the main project vendors an identical copy and a test asserts they match.

**Queue depth** always comes from simulator state (offline extraction uses the `noop` scheduler).

Outputs: `data/features/{dataset}/{trace}_actor.parquet` (Phase 4) and `_system.parquet` (Phase 7, after the RF is trained), keyed by `cycle_idx`, `actor_id`.

Tests: sequential stream → seq_score 1.0; random → < 0.1; iops/mbps match fixture; 60 system columns exactly.

---

## 8. Colab notebooks (`critiq-colab/notebooks/`)

Every notebook follows the same cell structure and runs top-to-bottom on a fresh Colab CPU runtime (GPU optional for the VAE):

1. **Title + purpose** (markdown): what it trains, inputs, outputs, how it fits CritiQ.
2. **Config cell**: all hyperparameters and repo ids in one dict; `SEED`.
3. **Setup**: `pip install` pinned deps; `from google.colab import userdata`; `HF_TOKEN = userdata.get("HF_TOKEN")`; `huggingface_hub.login`; clone the project repo (or upload `critiq_models/`) and `import critiq_models`.
4. **Load data** from the HF dataset repo (`datasets` or `hf_hub_download` of Parquet); print shapes and class balance.
5. **Train** with progress output.
6. **Evaluate** on the time-based test split; print tables; draw figures inline and save to `outputs/figures/`.
7. **Quality gate**: assert targets; if a target fails, print a clear warning (do not silently continue).
8. **Export**: weights + configs + metrics JSON + figures.
9. **Push to HF model repo** under a subfolder (`rf/`, `vae/`, `mlp/`) with a commit message containing metrics; update the model card.
10. **Summary** (markdown + printed): what was pushed, commit hash.

### 01_train_random_forest.ipynb
- Data: `actor_features` + FIU labels (from `fiu_process_map.csv` joined in the main project before push).
- Model: scikit-learn RandomForest, grid `n_estimators ∈ {100,150,300}` × `max_depth ∈ {8,12,16}`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight="balanced"`; ≤ 2,000 rows per actor per day.
- Metrics: macro F1 (target ≥ 0.85), per-class P/R/F1, latency-critical recall (target ≥ 0.90), confusion matrix, feature importances, inference time for 500 actors.
- Export with **skops** (`rf/model.skops`) — not pickle — plus `rf/config.json` (feature order, classes) and `rf/metrics.json`.

### 02_train_beta_vae.ipynb
- Runs **after notebook 01**. Data: stage-2 `system_stats` (60, including the RF class mix) + `aux_target` (log1p next-cycle P99 from noop simulation) for FIU + MSR train/val. The notebook checks that the dataset's `rf_revision` field matches the RF currently on the model repo and stops if not.
- Model: `critiq_models.architectures.BetaVAE` — encoder 60→128→64→(μ32, logvar32), decoder 32→64→128→60, aux head 32→32→1, ReLU.
- Standardize with train mean/std (exported).
- Loss = MSE + β·KL + λ·Huber; β warm-up 0→0.5 over 20 epochs; λ=1.0; Adam 1e-3; batch 256; ≤100 epochs; early stop patience 10.
- Post-training: k-means (k=8) on train μ; per-cluster covariance (Ledoit-Wolf); OOD thresholds = 99th percentile of reconstruction error and Mahalanobis distance on val.
- Metrics: active units (per-dim KL > 0.01, target ≥ 16), aux R² (≥ 0.5), silhouette (≥ 0.3), t-SNE figure, OOD score histograms for test vs Alibaba holdout.
- Export: `vae/model.safetensors`, `vae/config.json`, `vae/scaler.json`, `vae/kmeans.json` (centers + covariances), `vae/ood_thresholds.json`, `vae/metrics.json`.

### 03_train_policy_mlp.ipynb
- Runs **after notebook 02**. Data: stage-2 priority labels with actor class, confidence and the cycle's system stats (with class mix).
- Loads the VAE from the model repo to compute fingerprints (μ) inside the notebook.
- Model: `PolicyMLP` 38→64→32→4, ReLU, softmax; cross-entropy (class-weighted if imbalanced); Adam 1e-3; batch 256; ≤50 epochs; patience 8.
- Metrics: accuracy, macro F1, confusion matrix, per-class-of-actor accuracy.
- Export: `mlp/model.safetensors`, `mlp/config.json`, `mlp/metrics.json`.

### 04_deploy_hf_space.ipynb
- Copies `critiq_models/` into `hf_space/app/`, creates/updates the Space (`sdk: docker`), sets `MODEL_REPO` and `MODEL_REVISION` as Space variables, uploads the folder, polls until the Space is running, then calls `/health` and a sample `/v1/infer_cycle` and prints the response and latency.

Notebooks must be valid `.ipynb` JSON (nbformat 4), with outputs cleared before committing.

---

## 9. Hugging Face Space API (`critiq-colab/hf_space/`)

FastAPI in Docker (port 7860). Loads all artifacts from `MODEL_REPO@MODEL_REVISION` at startup; fails fast if any are missing.

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | — | status, model revision, loaded components |
| GET | `/v1/spec` | — | feature orders, classes, thresholds, versions |
| POST | `/v1/classify` | `actors: [{actor_id, features[12]}]` | per actor: class, confidence, margin, probabilities[5] |
| POST | `/v1/fingerprint` | `system_stats[60]` | fingerprint[32], recon_error, mahalanobis, nearest_cluster, pred_p99_log, ood_flags |
| POST | `/v1/policy` | `fingerprint[32]`, `actors: [{actor_id, class, confidence}]` | per actor: priority, probabilities[4] |
| POST | `/v1/infer_cycle` | `cycle_idx`, `system_stats[60]`, `actors[...]` | classify + fingerprint + policy for every actor in **one call** |

- Request/response validated with pydantic; reject wrong feature lengths with 422.
- If the Space is private, require `Authorization: Bearer <HF_TOKEN>`.
- Include `model_revision` in every response so runs can be traced to exact weights.
- `infer_cycle` returns the MLP output for every actor even though the **Guard (local, Tier 4) decides** whether to use it. The Space never makes mode decisions.

---

## 10. Main-project data preparation and labels

### 10.1 FIU process → class map (`labeling/fiu_process_map.py`)
- `critiq labels dump-fiu-processes` → `data/labels/fiu_process_candidates.csv` (name, request count, bytes, cumulative share, read ratio, mean size, small-write share, `suggested_class`, one-line reason).
- **Stop and ask the team** to fill `data/labels/fiu_process_map.csv` (`proc_name,class`) covering 95% of requests. Do not fill it yourself.

### 10.2 MSR behavior rules (`labeling/behavior_rules.py`)
Transparent threshold rules for test-only labels + per-host sanity report. Never used for training.

### 10.3 System statistics with class mix (`tier1_observer/system_stats.py`, run after the RF)
After `pull-models` brings the trained RF down: replay each trace with the noop scheduler, classify actors every cycle with the RF + stabilizer (exactly as Tier 2 does at runtime), tag each request with its actor's current stabilized class, and compute the 60 system statistics including the class mix. Record the RF revision used in every output file.

### 10.4 VAE auxiliary targets (`labeling/aux_targets.py`)
log1p of next-cycle P99 latency from the same noop replay, aligned to each system-stats row.

### 10.5 Priority labels (`labeling/priority_labels.py`)
Requires the trained RF (pulled from HF). For sampled (cycle, actor) pairs from train/val:
1. Snapshot the simulator at cycle start.
2. For each p ∈ {P0..P3} for the target actor (others at `rf_only_map` of their RF class), simulate `horizon_cycles` ahead with the BFQ scheduler.
3. Cost = Σ_c w_c × (P99_c / P99_c under all-P2) + starvation_penalty × (share of requests waiting > max_wait_ms).
4. Label = argmin cost; ties → less aggressive priority.
Parallelize with joblib; report label distribution and tie rate.

### 10.6 Pushing data (`hub/push_data.py`)
- `critiq hub push-data --stage 1` (before any training): actor features, FIU class labels, split definitions, `feature_spec.json` → private dataset repo.
- `critiq hub push-data --stage 2` (after the RF is on HF): system stats with class mix, aux targets, priority labels, and `rf_revision`.
- Every push writes a dataset card with row counts, splits, config hash and date.

### 10.7 Pulling models (`hub/pull_models.py`)
`critiq hub pull-models` downloads `model_repo@model_revision` into a local cache and copies each `metrics.json` into `research/results/model_reports/`.

---

## 11. Simulator (`critiq/sim/`)

- **Device models**: HDD = seek(√distance scaled between min/max) + rotation + size/transfer, ~0 seek for sequential; SSD = base(op) + size/bandwidth with parallel channels.
- **Calibration**: fit device params to MSR `resp_us` for requests arriving at an idle device; validate with noop on all requests; report Pearson/Spearman per host (target ≥ 0.85). Report honestly if missed.
- **Engine**: discrete-event, pluggable scheduler, per-request wait/service/total/class/priority records, snapshot/restore, ≥ 1M requests/minute.
- **Schedulers** (documented as approximations of Linux):
  - `noop` FIFO
  - `mq_deadline`: sector-sorted batches, read_expire 500 ms, write_expire 5000 ms, writes_starved 2, fifo_batch 16
  - `kyber`: read / sync-write / other domains, targets 2 ms read and 10 ms write, token throttling
  - `bfq`: per-actor weighted fair queueing by budget; priorities P0/P1/P2 → weights 800/400/100, P3 = idle class (served only when nothing else waits); simple interactive boost
  - `priority`: strict P0→P3 FIFO queues with starvation promotion (used for stand-alone analysis)
- The main result is **BFQ + CritiQ priorities** vs plain BFQ.

Tests: ordering, deadline expiry, starvation promotion, snapshot/restore determinism.

---

## 12. Tiers 2–7 in the main project

All model calls go through `critiq/inference/client.py`:

```python
class InferenceClient(Protocol):
    def infer_cycle(self, cycle_idx: int, system_stats: np.ndarray, actors: list[ActorFeatures]) -> CycleInference: ...
    def spec(self) -> ModelSpec: ...
```

- `RemoteClient` (remote.py): calls the Space `/v1/infer_cycle` with timeout + retries + backoff; raises `InferenceUnavailable` on failure.
- `HubLocalClient` (hub_local.py): loads skops/safetensors from the pulled HF cache using `critiq_models` code vendored into `critiq/inference/contract.py` (architectures + feature spec) — identical to Colab's copy, enforced by a test that compares file hashes.

Tiers:
- **Tier 2 Classifier**: takes client output; applies the stabilizer (class changes only after 2 consecutive wins or confidence > 0.8); emits `changed` flag.
- **Tier 3 Fingerprinter**: takes fingerprint and OOD scores; compares with thresholds from `/v1/spec`; returns `not_ready` until the 256-request window is full.
- **Tier 4 Guard**: state machine — start RF_ONLY; RF_ONLY on cold start, OOD, Page-Hinkley alarm (flush long windows, hold `change_rf_only_cycles`), or `InferenceUnavailable` with RF still available; BYPASS on low class entropy for 5 cycles, or OOD with mean confidence < 0.6, or no model available at all; FULL otherwise; hysteresis 3 cycles toward more aggressive modes; P0 share > 60% → demote P0 to P1. Log mode + reason per cycle.
- **Tier 5 Policy**: FULL → MLP priorities from the client; RF_ONLY → `rf_only_map`; BYPASS → no change.
- **Tier 6 Actuator**: `SimActuator` applies only changed priorities to the simulator scheduler; `LiveActuator` stub documents the future mapping P0→BE0, P1→BE2, P2→BE4, P3→IDLE via `ioprio_set` and cgroup `io.weight`.
- **Tier 7 Feedback**: per-request latency records; starvation promotion (waiting > max_wait_ms → up one level next cycle); bounded OOD-window buffer exported as a Parquet file for optional retraining in Colab.

`pipeline.py`: `run_critiq(trace, scheduler="bfq", config, client, ablation=None)` wires tiers 1–7 per cycle. At runtime the Observer builds the class mix from the stabilized classes Tier 2 held when each request arrived (i.e. up to the previous cycle), which is exactly how the training data in Section 10.3 was built, so training and runtime match. Ablations: `no_vae`, `plain_ae` (requires a β=0 no-aux VAE variant trained by notebook 02 with a flag and pushed as `vae_plain/`), `single_window`, `no_guard`, `no_change_detector`.

---

## 13. Single-page simulation view (`critiq-main/app/simulation_dashboard.py`)

One Streamlit page, no multipage navigation. Run with `streamlit run app/simulation_dashboard.py`.

Layout (top to bottom):

1. **Header**: project title, one-line explanation, links from `HUGGINGFACE.md`, model revision in use, inference mode, Space health indicator.
2. **Sidebar controls**: dataset + trace segment (default 60 s so a remote run stays quick), scheduler(s) to compare, inference mode (`remote` / `hub_local`), seed, play speed.
3. **Live replay panel**: step or play cycle by cycle — current Guard mode badge with reason, queue depth, table of actors (actor, class, confidence, priority, change arrow), and a small per-cycle latency sparkline.
4. **Tier walkthrough strip**: seven boxes (Observer → Feedback) showing the current cycle's key values for each tier so a reviewer can see the pipeline working.
5. **Comparison panel**: P99 by class per scheduler (bar), latency CDF for latency-critical class, throughput, Jain's fairness.
6. **Guard timeline**: modes over time for the segment.
7. **Load saved research runs**: pick any run from `research/results/runs/` to view without recomputing.

Keep plotting in Plotly; everything reads from pipeline outputs, not duplicate logic.

---

## 14. Build phases (stop after each)

Training follows the pipeline order: RF first, then the VAE (which uses RF output), then the MLP (which uses both).

| # | Folder | Build | Done when |
|---|---|---|---|
| 1 | main | Skeleton, config, schema, parsers, tests, `HUGGINGFACE.md` template | Real MSR files parse; summary printed |
| 2 | main | Simulator, device models, noop + priority schedulers, calibration | Calibration report per MSR host |
| 3 | main | mq-deadline, kyber, bfq | Baseline P50/P95/P99 table on one trace |
| 4 | main | Tier 1 per-actor features (12) | Actor feature tables for all traces; tests pass |
| 5 | main | FIU process dump → **stop for human labelling**; behavior rules; `push-data --stage 1` | Dataset repo has stage-1 data with card |
| 6 | colab | `critiq_models/` + notebook 01 (Random Forest) | RF on model repo with metrics |
| 7 | main | `pull-models` (RF); system stats with class mix; aux targets; priority labels; `push-data --stage 2` | Stage-2 data pushed; label distribution report |
| 8 | colab | Notebook 02 (beta-VAE, incl. `vae_plain/` ablation variant) | VAE on model repo; quality gates reported |
| 9 | colab | Notebook 03 (MLP), `hf_space/`, notebook 04 (deploy) | Space healthy; sample `/v1/infer_cycle` works |
| 10 | main | Inference clients, tiers 2–7, pipeline; remote vs hub_local consistency test | Identical decisions on ≥ 500 sampled cycles |
| 11 | main | Single-page dashboard | Dashboard runs a 60 s segment in both modes |
| 12 | main | Experiments, calculations, figures, reports | Everything in `research/` regenerated by `make research` |

---

## 15. Research folder: experiments and calculations

### 15.1 Experiments (`research/experiments/*.yaml`, run with `critiq experiment <name>`)
- `main_comparison`: noop, mq-deadline, kyber, bfq, bfq + static rf_only_map, **bfq + CritiQ**; FIU test period, MSR test period, Alibaba subset; 5 seeds.
- `ablations`: no_vae, plain_ae, single_window, no_guard, no_change_detector.
- `robustness`: (1) cold start first 10 s; (2) unseen Alibaba; (3) sudden shift — splice maintenance-heavy segment at 60 s, measure recovery cycles; (4) homogeneous segment (expect BYPASS, within 1%); (5) all-critical segment; (6) complex mix — 5–10 MSR actors merged onto one device; (7) simulator fidelity.
- `api_consistency`: remote vs hub_local on sampled cycles.

Each run writes `research/results/runs/<experiment>/<run_id>/` with request-level Parquet, cycle-level Parquet (mode, priorities, timings), and `run.json` (config hash, git commit, model revision, seed, timestamps). Append a line to `research/reports/experiment_log.md`.

### 15.2 Calculations (`research/calculations/*.py`, plain Python scripts, no notebooks)
- `latency_stats.py`: P50/P95/P99 per class per scheduler, mean ± std over seeds, **bootstrap 95% CIs** for P99.
- `significance.py`: paired comparison CritiQ vs BFQ per trace segment (Wilcoxon signed-rank) with effect sizes.
- `fairness_throughput.py`: Jain's index, MB/s, IOPS, max wait per class.
- `robustness_eval.py`: pass/fail per test against `safety_tolerance`.
- `overhead.py`: per-cycle CPU time per tier; API latency distribution in remote mode.
- `make_tables.py` and `make_figures.py`: regenerate every table and figure.

### 15.3 Required outputs
Tables (CSV + Markdown): main_comparison, ablations, robustness, calibration, rf_metrics, vae_quality, mlp_metrics, overhead, api_consistency.
Figures (PNG + PDF, 300 dpi, serif font): calibration_scatter, rf_confusion_matrix, rf_feature_importance, vae_tsne, vae_ood_scores, mlp_confusion_matrix, latency_cdf_critical, p99_by_scheduler_per_class (with CI error bars), throughput_by_scheduler, fairness_by_scheduler, guard_mode_timeline, ablation_p99, robustness_summary, tier_overhead.

`research/reports/SUMMARY.md`: setup, datasets, model revisions, headline numbers with CIs, robustness pass/fail, anything that missed its target, and limitations — written plainly.

---

## 16. CLI and Makefile (main)

Commands: `parse`, `calibrate`, `features`, `labels dump-fiu-processes`, `labels priority`, `hub push-data`, `hub pull-models`, `run`, `experiment <name>`, `calc <name>`, `dashboard`.

Make targets: `install`, `test`, `lint` (ruff), `parse`, `calibrate`, `features`, `push-data`, `pull-models`, `experiments`, `calculations`, `research` (experiments + calculations + tables + figures + summary), `dashboard`.

---

## 17. Data acquisition (instruct, do not automate)

MSR Cambridge and FIU traces come from the SNIA IOTTA repository; Alibaba block traces from Alibaba's public release. Print clear instructions for placing them in `critiq-main/data/raw/<dataset>/` and check presence with helpful errors. Never use unofficial mirrors.

---

## 18. Definition of done

- All phases complete; `make test` green in `critiq-main`.
- All four notebooks run top-to-bottom on a fresh Colab runtime and push to Hugging Face.
- The Space is healthy and `HUGGINGFACE.md` lists the working links.
- `make research` regenerates every table, figure and `SUMMARY.md` from raw traces + pinned model revision.
- `streamlit run app/simulation_dashboard.py` shows the full simulation on one page.
- READMEs explain everything in plain language for a first-time reader.
