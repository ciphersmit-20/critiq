# CritiQ v2 — handover notes for Claude Code

Read this first when continuing the project. `CRITIQ_V2_CLAUDE_CODE_PROMPT.md` is the original
specification; the design has since changed in the ways listed below, with the user's agreement.

## What the project claims

When several workloads share one disk, CritiQ gives latency-sensitive workloads priority and so
lowers their latency **compared with plain Linux `mq-deadline`**, without ever being much worse.
Inspiration paper: ACARS (JCCE 2026) — Random Forest + DQN for *CPU* scheduling on *synthetic*
data. The user wants different models, with a generative-AI element.

## Design as it stands (2 Oct 2026)

* **Shared devices** (`critiq/devices.py`, config section `devices`, run-all stage `devices`).
  Each MSR file is one volume with one actor; alone it never competes with anything. Groups of
  volumes are replayed at their recorded times on one simulated disk array sized from the
  offered load. Stages after parse/calibrate read `data/devices/msr/`; parse and calibrate use
  the volumes (`list_traces(..., volumes=True)`). Devices: `srv_proj`, `srv_prn`, `mix_a`,
  `mix_b`, and `mix_c` (held out for testing).
* **CritiQ drives `mq-deadline`** (`sim.scheduler`), which has Linux's I/O priority classes:
  P0 real-time, P1/P2 best-effort, P3 idle, 10 s aging. In this simulator plain mq-deadline
  beats noop/kyber/BFQ by a wide margin (it sorts by disk position), so BFQ was dropped as the
  base. Offline replays (features, system statistics, labels) also use `sim.scheduler`.
* **Tier 2 = Trace Transformer** (`seq/` on the model repo): a ~76k-parameter GPT-style causal
  Transformer over an actor's last 32 requests of the window, each request four tokens
  (operation, size, offset jump, time gap; `feature_spec.py`, `tier1_observer/tokens.py`).
  Pre-trained to predict the next request, then fine-tuned to the class. The Random Forest
  (`rf/`) is only a baseline: ablation `rf_classifier`.
* **Tier 3 beta-VAE and Tier 5 MLP** are unchanged (MLP trained on counterfactual-simulation
  labels, not reinforcement learning).
* **Evaluation:** `main_comparison` and `ablations` use the busiest 10% of 10-minute windows of
  each test period (where requests compete); `typical_load` uses random windows; `robustness`
  as before. Arms: `noop`, `kyber`, `bfq`, `mq_deadline` (baseline), `static_map`, `critiq`.
* Names are classifier-neutral: `clf_class`, `clf_confidence`, `clf_revision`, Guard mode
  `CLASS_ONLY`, config `class_map`, policy `static_map`.

Go/no-go evidence (before the Transformer, static class→priority map on mq-deadline, 24
ten-minute windows): latency-critical P99 lower in 18, unchanged in 3, worse by 3–6% in 3;
median −4%, best −41%; paid for by maintenance/system I/O.

## Running it

```bash
cd critiq-main
python -m pip install -e .
python -m critiq.cli run-all          # resumable; re-run after any interruption
python -m critiq.cli run-all --status # which stages are done
```

Stages: check → parse → devices → calibrate → features → push1 (stage-1 data incl. token
sequences) → train_clf (notebook 01 as a script) → labels (class tables, system statistics,
priority labels; resumable per trace) → push2 → train_vae → train_mlp → deploy (Space) → pull →
research (experiments + calculations → `critiq-main/research/reports/SUMMARY.md`).
`--offline` does everything without Hugging Face. If a stage fails: read
`critiq-main/data/training/<stage>.log` or `critiq-main/research/logs/critiq.log`, fix, then
`run-all --restart-from <stage>`.

## Decisions made with the user (do not silently revert)

* **MSR only** (FIU and Alibaba could not be downloaded). `labeling.label_source:
  msr_behavior_rules`: class labels are threshold rules over the 12 actor features. The Random
  Forest re-learns them; the Transformer sees only raw requests. SUMMARY.md states the limits.
* **Hugging Face account: `CipherSmit`** — `CipherSmit/critiq-v2-data` (private),
  `CipherSmit/critiq-v2-models`, Space `CipherSmit/critiq-v2-api`
  (https://ciphersmit-critiq-v2-api.hf.space). The GitHub remote stays `spinaprinceps/CritQ`.
* BYPASS = everyone back to P2 (plain mq-deadline); the MLP input uses the classifier's raw
  class/confidence; all schedulers are compared on the same reference class tags.
* Parameters the spec does not fix are marked "assumed" in `configs/default.yaml`.

## Known weaknesses to state honestly

* Disk-model calibration missed its 0.85 correlation target on all 8 volumes (≤ 0.21), so
  results are relative comparisons on the same simulated device, not absolute latencies.
* Shared devices are a modelling choice (the volumes were recorded on separate storage).
* Class labels are rule-defined, not ground truth about applications.

## Rules

* **Never handle tokens.** The user logs in themselves (tokens pasted in chat were not used; the
  user was told to revoke them). Login command for the user to run:
  `python -c "from huggingface_hub import login; login(token=input('Paste token: ').strip(), add_to_git_credential=False)"`
  The code reads `HF_TOKEN` or the saved login (`huggingface_hub.get_token()`).
* The user wants every piece of work **committed and pushed to `main`** of
  https://github.com/spinaprinceps/CritQ with a descriptive message as it is done.
* Keep `critiq-colab/critiq_models` and `critiq-main/critiq/inference/_vendor/critiq_models`
  identical: edit the colab copy, then `python critiq-main/tools/sync_vendor.py`.
  Notebooks are generated: edit `critiq-colab/tools/build_notebooks.py`, then run it.
* No synthetic data in results; synthetic fixtures only in `tests/`. Tests switch shared devices
  off with `tests.helpers.PER_VOLUME`.

## This machine (Windows laptop, 16 GB RAM, 16 logical cores)

* The project lives at `C:/Users/Smit/Major_critq/CritQ`, **outside OneDrive** (OneDrive used
  26 GB of memory trying to sync the traces).
* Memory is the limit: a 66 M-request device needs several GB per process. Keep
  `labeling.parallel_traces: 1` and `parallel_label_traces: 2`; close other applications
  before a full run.
* pip's Scripts folder is not on PATH: use `python -m critiq.cli …`, `python -m streamlit …`.
  No `make`: each Makefile target is one `python -m critiq.cli …` command.
* Folder names cannot contain `:` (run ids are sanitised in critiq/runs.py). `plotly` stays `<6`.
* In Git Bash, do not put Python containing `\n` escapes in a heredoc; write a script file.

## Rough running time here (CPU only)

Parse 14 min, devices 2 min, features about 45 min, stage-1 push 15 min, classifier training
about 45 min, stage-2 tables about 2 h, priority labels and experiments: an hour or more each.
