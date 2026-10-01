# CritiQ v2 — handover notes for Claude Code

Read this first when continuing the project on a new machine. The full specification is
`CRITIQ_V2_CLAUDE_CODE_PROMPT.md`; the code follows it except for the decisions below.

## State (all code done, no real results yet)

All 12 build phases are implemented and tested (≈100 pytest tests, incl. slow end-to-end
ones). What remains is **running it on real data**:

```bash
cd critiq-main
python -m pip install -e .
python -m critiq.cli run-all          # resumable; re-run after any interruption
python -m critiq.cli run-all --status # which stages are done
```

`run-all` (critiq/run_all.py) does: check → parse → calibrate → features → push stage-1 data →
train RF (notebook 01 run as a script, CPU) → pull RF + priority labels → push stage-2 →
train VAE (02) → train MLP (03) → deploy Space (04) → pull models → experiments + calculations
→ `critiq-main/research/reports/SUMMARY.md`. `--offline` does everything without Hugging Face.
If a stage fails: read `critiq-main/data/training/<stage>.log` or `critiq-main/research/logs/critiq.log`,
fix, then `run-all --restart-from <stage>`.

## Redesign in progress (2 Oct 2026) — read before running anything

The first real run showed the original design cannot produce a result: every MSR file is one
volume = one actor, and a volume replayed alone on its own disk never competes with anything.
Agreed with the user (who allows architecture changes): the goal is **lower latency-critical
latency than `mq-deadline`**, with models that differ from the inspiration paper (ACARS:
Random Forest + DQN for CPU scheduling on synthetic data).

Done:

* **Shared devices** (`critiq/devices.py`, config section `devices`, run-all stage `devices`):
  groups of volumes replayed at their recorded times on one simulated disk array, sized from
  the offered load. Later stages read `data/devices/msr/`; parse and calibrate still use the
  volumes (`list_traces(..., volumes=True)`). Hold-out device: `mix_c`.
* **`mq-deadline` with I/O priority classes** (as Linux has): P0 real-time, P1/P2 best-effort,
  P3 idle, 10 s aging. At default priorities it is unchanged plain mq-deadline.
* Go/no-go on 24 ten-minute segments (rule-copy RF, static class→priority map): in this
  simulator plain mq-deadline beats noop/kyber/BFQ by a wide margin (it sorts by disk position),
  so **CritiQ must drive mq-deadline, not BFQ**. Static priorities on mq-deadline lowered
  latency-critical P99 in 18 of 24 segments (3 unchanged, 3 worse by 3–6%; median −4%, up to −41%),
  paid for by maintenance/system I/O.

Still to do: make mq-deadline the CritiQ scheduler everywhere (priority labels, experiments,
dashboard); replace the Random Forest with a small GPT-style Transformer over each actor's
request sequence (RF kept only as an ablation); stage-2 resume + memory cap for priority
labels; delete the stale per-volume files in `data/features/msr` before re-running features;
then `run-all --restart-from features`.

Hugging Face account is now **CipherSmit**. The project lives at
`C:/Users/Smit/Major_critq/CritQ`, outside OneDrive (OneDrive ran out of memory trying to
sync the traces).

## Decisions made with the user (do not silently revert)

* **MSR only.** FIU and Alibaba could not be downloaded.
  `labeling.label_source: msr_behavior_rules` — RF labels come from the threshold rules in
  `labeling.behavior_rules` (user chose this over per-server-role labels, knowing the RF will
  largely re-learn the rules; SUMMARY.md states this as a limitation automatically).
* **Hold-out:** `split.holdout_traces: {msr: auto}` holds out ~20% of MSR servers (seeded) as
  test-only; robustness test `unseen_hosts` uses them (unseen_alibaba is skipped without Alibaba).
* **Hugging Face account: `CipherSmit`** — repos `CipherSmit/critiq-v2-data` (private),
  `CipherSmit/critiq-v2-models`, Space `CipherSmit/critiq-v2-api`
  (https://ciphersmit-critiq-v2-api.hf.space). Already set in `configs/default.yaml`,
  `HUGGINGFACE.md` and the notebooks.
* BYPASS = everyone back to P2 (plain BFQ); MLP input uses the RF's raw class/confidence;
  all schedulers are compared on the same reference class tags; seeds pick segment starts.
* Parameters the spec does not fix are marked "assumed" in `configs/default.yaml`.

## Rules

* **Never handle tokens.** The user logs in themselves (a token was once pasted in chat; it was
  not used and they were told to revoke it). Login command for the user to run:
  `python -c "from huggingface_hub import login; login(token=input('Paste token: ').strip(), add_to_git_credential=False)"`
  The code reads `HF_TOKEN` or the saved login (`huggingface_hub.get_token()`).
* The user wants every piece of work **committed and pushed to `main`** of
  https://github.com/spinaprinceps/CritQ with a descriptive message as it is done.
* Keep `critiq-colab/critiq_models` and `critiq-main/critiq/inference/_vendor/critiq_models`
  identical: edit the colab copy, then `python critiq-main/tools/sync_vendor.py`.
  Notebooks are generated: edit `critiq-colab/tools/build_notebooks.py`, then run it.
* No synthetic data in results; synthetic fixtures only in `tests/`.

## Windows gotchas seen on the first machine

* pip's Scripts folder is not on PATH: use `python -m critiq.cli …`, `python -m streamlit …`,
  and the Python login one-liner above instead of `critiq`, `streamlit`, `hf`.
* No `make`: each Makefile target is one `python -m critiq.cli …` command.
* Folder names cannot contain `:` (run ids are sanitised in critiq/runs.py).
* `plotly` must stay `<6` (Streamlit 1.28's plotly.js cannot decode plotly 6 arrays).
* Keep data off OneDrive-synced folders and make sure there is disk space (tens of GB for all
  MSR volumes; 5–10 volumes is a good first run).

## Expected running time on a laptop (CPU only, no GPU needed)

Parsing + features: roughly an hour per ~10 GB of MSR CSV. Model training: minutes.
Priority labels (50k counterfactual simulations) and the experiments: several hours.
Start with 5–10 MSR volumes to get complete results early, then add more and re-run.
