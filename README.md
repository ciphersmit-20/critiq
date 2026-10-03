# CritiQ v2

A learned, seven-tier disk I/O prioritisation system, evaluated by trace-driven simulation
(final-year major project, SIT Tumakuru, ISE, 2025–26).

When several workloads share a disk, CritiQ recognises the latency-sensitive ones with a small
GPT-style Transformer over their request sequences, fingerprints the overall load with a
beta-VAE, and sets Linux `mq-deadline` I/O priority classes with a policy network — falling
back to safe behaviour whenever the models are unsure. It is compared against plain `mq-deadline`.

## Quick start: run the whole project on a new laptop

Needs Windows/macOS/Linux with **Python 3.12**, **Git**, about **50 GB free disk**, no GPU.

1. Get the code:

   ```bash
   git clone https://github.com/spinaprinceps/CritQ.git
   cd CritQ/critiq-main
   python -m pip install -e .
   ```

2. Put the **MSR Cambridge** trace files (`.csv` or `.csv.gz`, as downloaded — do not rename or
   convert) into `CritQ/critiq-main/data/raw/msr/`. 5–10 volumes is a good first run.
3. Log in to Hugging Face **yourself** (paste a *Write* token from huggingface.co → Settings →
   Access Tokens; never share it in chat or commit it):

   ```bash
   python -c "from huggingface_hub import login; login(token=input('Paste token: ').strip(), add_to_git_credential=False)"
   ```

4. Run everything (leave the laptop plugged in; it can take several hours):

   ```bash
   python -m critiq.cli run-all
   ```

   If it stops (laptop restart, error), run the same command again — finished stages are skipped.
   `python -m critiq.cli run-all --status` shows progress. The results end up in
   `critiq-main/research/reports/SUMMARY.md`, with tables and figures in `critiq-main/research/results/`.
5. Show the project in the terminal (about a minute). It walks through the pipeline as input -> output:
   the dataset and its size, one real 500 ms cycle through all seven tiers, and the results against plain
   mq-deadline:

   ```bash
   python -m pip install -e ".[demo]"    # once: rich + plotext
   python -m critiq.cli demo --step
   ```

   `--step` pauses after every section, `--section 9` shows one section, `--device srv_prn` picks another
   shared device, `--seed 43` another busy window, `--no-live` skips the live simulation, `--plain` prints
   ASCII only, `--save-figures` also writes the charts as PNG.
6. Look at the results in the dashboard:

   ```bash
   python -m streamlit run app/simulation_dashboard.py
   ```

**Results so far** (8 MSR volumes on 5 shared devices, 2 Oct 2026): in the busiest periods CritiQ lowers the
P99 latency of latency-critical I/O by a median 4.7% (mean 10.5%; better in 43 of 50 windows, worse in 4) against
plain `mq-deadline`, and a fixed class-to-priority map driven by the same classifier does slightly better
(median 6.6%, better in 47 of 50); background I/O gets slower in exchange (system I/O P99: median +19%). Full numbers, missed targets and limitations:
[`critiq-main/research/reports/SUMMARY.md`](critiq-main/research/reports/SUMMARY.md).

| Folder | What | Start here |
|---|---|---|
| [`critiq-main/`](critiq-main/README.md) | Parsing, simulator, the seven tiers, data preparation, experiments, results, dashboard | `critiq-main/README.md` |
| [`critiq-colab/`](critiq-colab/README.md) | The four notebooks (Trace Transformer classifier → beta-VAE → MLP → API deployment) and the Hugging Face Space | `critiq-colab/README.md` |
| [`PROJECT_DOCUMENTATION.md`](PROJECT_DOCUMENTATION.md) | The complete project documentation | — |
| [`WALKTHROUGH_EXPLAINED.md`](WALKTHROUGH_EXPLAINED.md) | The terminal walkthrough explained step by step | — |

Trained models and the REST API live on Hugging Face; the links are in
[`critiq-main/HUGGINGFACE.md`](critiq-main/HUGGINGFACE.md).
