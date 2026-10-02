# CritiQ v2 — Complete Project Documentation

Learned disk I/O prioritisation on top of the Linux `mq-deadline` scheduler, evaluated by
trace-driven simulation on real server traces.

Final-year major project, SIT Tumakuru, ISE, 2025–26.
State of this document: first complete run, 2 October 2026.

For presenting the terminal walkthrough (`python -m critiq.cli demo`), see
`WALKTHROUGH_EXPLAINED.md`: every screen explained step by step, with the questions a panel
may ask and their answers.

---

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [Background you need](#2-background-you-need)
3. [Relation to the inspiration paper and what is new](#3-relation-to-the-inspiration-paper-and-what-is-new)
4. [The dataset (input)](#4-the-dataset-input)
5. [Shared devices: making workloads compete](#5-shared-devices-making-workloads-compete)
6. [The simulator](#6-the-simulator)
7. [Workload classes and how they are labelled](#7-workload-classes-and-how-they-are-labelled)
8. [The seven tiers, one by one](#8-the-seven-tiers-one-by-one)
9. [The three models and how they are trained](#9-the-three-models-and-how-they-are-trained)
10. [The end-to-end pipeline (14 stages)](#10-the-end-to-end-pipeline-14-stages)
11. [How the system is evaluated](#11-how-the-system-is-evaluated)
12. [Results](#12-results)
13. [Missed targets and limitations](#13-missed-targets-and-limitations)
14. [Design decisions and why they were made](#14-design-decisions-and-why-they-were-made)
15. [Problems met during the work and how they were solved](#15-problems-met-during-the-work-and-how-they-were-solved)
16. [How to run everything](#16-how-to-run-everything)
17. [Repository layout](#17-repository-layout)
18. [Questions a reviewer is likely to ask](#18-questions-a-reviewer-is-likely-to-ask)
19. [Glossary](#19-glossary)

---

## 1. The project in one page

**Problem.** A server's disk is usually shared by several workloads at once: a service
answering user requests, a backup job, a logger, a file copy. The Linux I/O scheduler decides
the order in which their requests reach the disk. The standard scheduler for disks,
`mq-deadline`, treats requests from all workloads almost alike, so an urgent request can wait
behind bulk work and its latency spikes.

**Idea.** Every 500 ms, CritiQ looks at what each workload is doing, recognises which ones
are latency-sensitive, and tells the scheduler to serve those first — without starving the
rest. It does this through the I/O priority classes that `mq-deadline` already supports
(real-time, best-effort, idle).

**How.** Seven steps ("tiers") run in every cycle:

| Tier | Name | Job | Uses a model? |
|---|---|---|---|
| 1 | Observer | Measure what every workload is doing | No |
| 2 | Classifier | Decide what kind of workload each one is | Trace Transformer |
| 3 | Fingerprinter | Summarise the whole disk's state; detect unfamiliar situations | beta-VAE |
| 4 | Guard | Decide how much to trust the models this cycle | No (rules) |
| 5 | Policy | Choose a priority for each workload | MLP |
| 6 | Actuator | Hand the priorities to the scheduler | No |
| 7 | Feedback | Measure the result; protect workloads from starving | No |

**Evaluation.** Real one-week block traces from Microsoft Research Cambridge servers
(95 million requests) are replayed through a disk simulator under several schedulers. The
question: is the 99th-percentile (P99) latency of latency-critical requests lower with CritiQ
than with plain `mq-deadline`?

**Result (50 busy 10-minute windows of the test period).**

| Scheduler | Latency-critical P99 vs plain mq-deadline | Windows better / worse |
|---|---|---|
| mq-deadline + CritiQ | median −4.7%, mean −10.5% | 43 / 4 of 50 |
| mq-deadline + static class map (Tiers 1–2 + a fixed table) | median −6.6%, mean −12.3% | 47 / 1 of 50 |

The gain is consistent (Wilcoxon p ≈ 2.6 × 10⁻⁶) but modest, and it is paid for by
background I/O: system-class P99 rises by a median 19%.

**What this means.** Recognising workload types from raw request sequences with a small
Transformer, and mapping them to scheduler priority classes, reliably speeds up urgent I/O in
busy periods. The learned policy on top (VAE + MLP) does not beat the simple fixed table; its
value, together with the Guard, is safety — it prevents rare large losses.

---

## 2. Background you need

### 2.1 Disk I/O and the scheduler

A program reads or writes data by sending **requests** to the disk: "read 4 KB at offset X",
"write 64 KB at offset Y". When requests arrive faster than the disk can serve them, they wait
in a queue. The **I/O scheduler** is the part of the operating system that picks which queued
request goes next.

On a hard disk the order matters a lot. The head must physically move to the right position
(a *seek*) and wait for the platter to rotate. Serving requests in an order that keeps the
head moving steadily in one direction — like a lift (elevator) serving floors in order — is
much faster than jumping back and forth.

### 2.2 Latency and why P99

**Latency** of a request = time from the moment it arrives to the moment it completes
(waiting time + service time).

The *average* latency hides the problem users feel. If 99 requests take 5 ms and one takes
2 seconds, the average looks fine but one user waited 2 seconds. So storage systems are judged
on **tail latency**: the **P99** is the time within which 99% of requests finished. Only the
slowest 1% took longer. Lower is better.

### 2.3 The Linux schedulers compared here

| Scheduler | What it does | In this project |
|---|---|---|
| `noop` | First come, first served | Baseline |
| `mq-deadline` | Sorts requests by disk position (elevator), but gives every request a deadline (500 ms for reads, 5 s for writes) so none waits forever | **The main baseline, and the scheduler CritiQ drives** |
| `kyber` | Throttles request types to hit latency targets (2 ms reads, 10 ms writes) | Baseline |
| `bfq` | Shares the disk fairly between workloads by weight | Baseline |

### 2.4 I/O priority classes

Since Linux 5.14, `mq-deadline` keeps separate queues for three **priority classes** and
serves them in order:

| Class | Meaning |
|---|---|
| real-time | Served first |
| best-effort | The default for everything |
| idle | Served only when nothing else is waiting |

To stop starvation, a lower-class request that has waited 10 seconds is served anyway.

CritiQ assigns each workload one of four priorities, which map onto these classes:

| CritiQ priority | mq-deadline class |
|---|---|
| P0 | real-time |
| P1 | best-effort |
| P2 (default) | best-effort |
| P3 | idle |

When every workload is at the default P2, the scheduler behaves exactly like plain
`mq-deadline`.

### 2.5 What a trace is, and what trace-driven simulation is

A **block trace** is a recording of every request real servers sent to their disks: time,
which disk, read or write, offset, size. **Trace-driven simulation** replays those recorded
requests into a software model of a disk and a scheduler. The requests are real; the disk and
scheduler are simulated. This lets the same real workload be replayed under different
schedulers and compared fairly.

---

## 3. Relation to the inspiration paper and what is new

The project was inspired by **ACARS** (Savarimalai et al., "A Context-Aware Intelligent
Scheduling Framework for Modern Operating Systems Using Hybrid Machine Learning Models",
*Journal of Computational and Cognitive Engineering*, 2026). ACARS classifies *processes* with
a Random Forest and schedules the *CPU* with a Deep Q-Network, evaluated on *synthetic* data.

| | ACARS (the paper) | CritiQ v2 (this project) |
|---|---|---|
| Resource | CPU | Disk I/O |
| Data | Synthetic ("generative datasets") | Real MSR Cambridge server traces |
| Classifier | Random Forest on 18 hand-made features | **Trace Transformer**: a small GPT-style model over raw request sequences, with generative pre-training |
| Decision maker | Deep Q-Network (reinforcement learning) | MLP trained on counterfactual-simulation labels, plus a beta-VAE context model |
| Safety | Not addressed | **Guard** with three modes and anomaly detection |
| Compared against | CFS, round-robin | Linux `mq-deadline`, also `noop`, `kyber`, `bfq` |

The generative-AI element is the Trace Transformer: it is first trained to *predict the next
request* in a workload's request stream (the same self-supervised idea as language models),
and only then taught to classify. The beta-VAE is also a generative model.

---

## 4. The dataset (input)

**Source:** MSR Cambridge block I/O traces, from the SNIA IOTTA repository. They record every
disk request made by 13 production servers at Microsoft Research Cambridge during one week
starting 22 February 2007. This project uses 8 volumes from 3 of those servers.

**One record:** timestamp, server name, disk number, read/write, offset (bytes), size
(bytes), and the response time the real system measured.

| Trace file | Workload (server_disk) | Server role | File size | Requests | Reads | Data moved |
|---|---|---|---|---|---|---|
| CAM-02-SRV-lvm0 | proj_0 | Project directories | 233 MB | 4,224,524 | 12% | 165 GB |
| CAM-02-SRV-lvm1 | proj_1 | Project directories | 1,306 MB | 23,639,742 | 89% | 833 GB |
| CAM-02-SRV-lvm2 | proj_2 | Project directories | 1,615 MB | 29,266,482 | 88% | 1,272 GB |
| CAM-02-SRV-lvm3 | proj_3 | Project directories | 120 MB | 2,244,644 | 95% | 22 GB |
| CAM-02-SRV-lvm4 | proj_4 | Project directories | 350 MB | 6,465,639 | 99% | 155 GB |
| CAM-USP-01-lvm0 | prn_0 | Print server | 292 MB | 5,585,886 | 11% | 63 GB |
| CAM-USP-01-lvm1 | prn_1 | Print server | 597 MB | 11,233,411 | 75% | 228 GB |
| CAMRESISAA02-lvm0 | prxy_0 | Firewall / web proxy | 659 MB | 12,518,968 | 3% | 61 GB |
| **Total** | 8 volumes, 3 servers | | **5.2 GB** | **95,179,296** | | **2,800 GB** |

All 95,179,296 rows parsed with **0 malformed rows**. The trace covers 7.0 days.

The workloads are very different from each other, which is what makes them interesting:
`prxy_0` is an almost pure stream of small writes; `proj_4` is almost pure reads; the load is
bursty (a volume can be nearly silent for hours and then issue hundreds of requests per second).

**Terminology:** each volume is one **actor** (also called a *workload* in this document).

---

## 5. Shared devices: making workloads compete

### 5.1 The problem that was discovered

Each MSR file is one volume recorded on its own storage. Replaying one volume alone on its
own simulated disk means it never competes with anything — there is nothing to prioritise.
The first design did exactly that, and would have produced a meaningless result (CritiQ
identical to the baseline).

### 5.2 The solution

Several volumes are replayed **together, at their recorded times, on one simulated disk
array**. This models the situation the project is about: several workloads sharing storage.

| Shared device | Workloads on it | Requests | Disks in array | Used for |
|---|---|---|---|---|
| `srv_proj` | proj_0 … proj_4 (the whole project server) | 65,841,031 | 6 | train / validation / test |
| `srv_prn` | prn_0, prn_1 (the whole print server) | 16,819,297 | 2 | train / validation / test |
| `mix_a` | proj_0, prn_1, prxy_0 | 27,976,903 | 2 | train / validation / test |
| `mix_b` | proj_1, proj_4, prn_0, prxy_0 | 48,210,235 | 5 | train / validation / test |
| `mix_c` | proj_2, proj_3, prn_0, prn_1, prxy_0 | 60,849,391 | 5 | **test only** (never trained on) |

Details:

- **Time alignment:** all volumes were recorded in the same week, so their real timestamps
  are kept. Workloads overlap exactly as they did in reality.
- **Separate space:** each volume gets its own byte range on the shared device.
- **Sizing the array:** the number of disks is chosen so that in the 95th-percentile busiest
  10-minute window the estimated utilisation is at most 90%. The device is therefore busy but
  not permanently overloaded; the busiest windows are the ones where scheduling matters.

This is a **modelling choice** and is stated as a limitation (Section 13).

### 5.3 Splitting the week

The split is **by time, never at random** (random splits would leak the future into training):

| Period | Share of the week | Used for |
|---|---|---|
| Training | first 70% | Training the models |
| Validation | next 15% | Early stopping, and every design decision |
| Test | last 15% | Reported results only |

`mix_c` is held out completely: its whole week is test data.

---

## 6. The simulator

### 6.1 Disk model

A rotating hard disk is modelled as:

```
service time = seek + rotation + transfer
seek      = 0.5 ms … 8.0 ms, growing with the square root of the head's travel distance
rotation  = 4.17 ms on average (7200 rpm)
transfer  = size / 120 MB/s
```

A request that starts within 64 KB of where the head stopped is *sequential*: no seek and no
rotation. A **disk array** of *n* disks serves up to *n* requests at once, each by the disk
whose head is nearest (an approximation of a mirrored array).

An SSD model exists too (fixed base latency + size/bandwidth, 4 channels) but the experiments
use the hard-disk model.

### 6.2 Engine

A discrete-event simulator: it processes request arrivals and completions in time order,
asks the scheduler which request to dispatch whenever a disk is free, and records for every
request its wait, service and total time, its class and its priority. It can **snapshot and
restore** its state, which is what makes "what-if" simulations possible (Section 9.3).

### 6.3 Schedulers

All are approximations of the Linux schedulers, documented as such in the code:

- **`noop`** — FIFO.
- **`mq-deadline`** — per priority class: separate sector-sorted lists and FIFOs for reads and
  writes; batches of up to 16 requests in ascending sector order; reads preferred unless writes
  have been passed over twice; a request past its deadline (500 ms read, 5 s write) jumps the
  order. Priority classes real-time / best-effort / idle with 10 s aging.
- **`kyber`** — token-based throttling per request type against latency targets.
- **`bfq`** — weighted fair queueing per workload with an idle class and an interactive boost.

### 6.4 Calibration (and its failure)

The disk model's parameters were fitted to the response times recorded in the MSR traces and
then checked by correlation. **This check failed on all 8 volumes** (Pearson correlation
between −0.17 and 0.21; target 0.85). The real systems were RAID arrays with caches, which a
single-disk model cannot reproduce. The consequence is stated plainly: results are
**relative comparisons between schedulers on the same simulated device**, not predictions of
real-world milliseconds.

---

## 7. Workload classes and how they are labelled

CritiQ sorts workloads into five classes:

| Class | Behaviour | Example | Default priority |
|---|---|---|---|
| latency-critical | Many small random reads; someone is waiting | Database serving queries | P0 (real-time) |
| interactive | Read-leaning, small, bursty | A user browsing files | P1 (best-effort) |
| throughput | Large sequential transfers | File copy, media streaming | P2 (best-effort) |
| maintenance | Large writes at a low rate | Backup, cleanup | P3 (idle) |
| system | A trickle of small writes | Logging, journaling | P3 (idle) |

### Where the labels come from

The MSR traces do not say which application issued a request, so there is no ground truth.
Labels are produced by **transparent threshold rules** over the 12 features of a workload's
last second (Section 8.1). Rules are checked in this order; the first match wins:

| Class | Rule |
|---|---|
| system | ≤ 20 requests/s **and** ≥ 60% of requests are small writes (≤ 16 KB) |
| latency-critical | ≥ 70% reads **and** mean size ≤ 16 KB **and** ≤ 30% sequential **and** ≥ 50 requests/s |
| throughput | ≥ 60% sequential **and** mean size ≥ 64 KB **and** ≥ 5 MB/s |
| maintenance | ≤ 30% reads **and** mean size ≥ 32 KB **and** ≤ 50 requests/s |
| interactive | ≥ 50% reads **and** mean size ≤ 32 KB **and** bursty arrivals (gap CV ≥ 1) |

A window matching no rule has no label (this happens in 40–70% of windows). At runtime the
classifier must still pick a class for it.

**Important consequence:** the classes are *defined by these rules*, not by knowledge of the
real applications. This is a limitation (Section 13).

---

## 8. The seven tiers, one by one

One cycle = 500 ms. Each tier is described as *what goes in → what comes out*. The values
quoted come from the configuration file `critiq-main/configs/default.yaml`.

### Tier 1 — Observer

**Purpose:** measure. No model, only counting.

**Input:** the raw stream of requests.

**Output (a): 12 features per active workload**, over the last 1 second. A workload is
"active" if it issued at least 8 requests in that second.

| # | Feature | Meaning |
|---|---|---|
| 1 | read_ratio | Share of requests that are reads |
| 2 | mean_size_log2 | log₂ of the mean request size |
| 3 | size_cv | How variable the sizes are (std / mean) |
| 4 | seq_score | Share of the last 8 requests that continue where the previous one ended |
| 5 | gap_mean_us | Mean time between requests |
| 6 | gap_cv | How bursty the arrivals are (std / mean of gaps) |
| 7 | iops | Requests per second |
| 8 | mbps | MB per second |
| 9 | small_write_share | Share of requests that are writes ≤ 16 KB |
| 10 | offset_spread | How much of the device the requests span |
| 11 | queue_depth | The workload's requests currently outstanding |
| 12 | time_of_day | Fraction of the day (0–1) |

**Output (b): request tokens per active workload** — the workload's last 32 requests inside
the window, each turned into four small integers. This is the Transformer's input.

| Token field | Values | Meaning |
|---|---|---|
| op | 2 | read / write |
| size | 12 | size bucket, by powers of two from 512 B to ≥ 1 MB |
| jump | 14 | distance from the end of the workload's previous request: first request, sequential, or forward/backward by ≤ 64 KB, ≤ 1 MB, ≤ 16 MB, ≤ 256 MB, ≤ 4 GB, more |
| gap | 8 | time since the workload's previous request: < 0.1 ms, < 1 ms, < 10 ms, < 100 ms, < 1 s, < 10 s, ≥ 10 s |

If the window holds fewer than 32 requests, the sequence is padded on the left.

**Output (c): 60 system statistics** describing the whole disk: 20 numbers for each of three
windows (the last 16, 64 and 256 requests) — an 8-bin size histogram, read share,
sequentiality, gap mean and variability, requests/s, MB/s, mean queue depth, and the **class
mix** (which share of recent requests came from each class, as decided by Tier 2 in earlier
cycles).

### Tier 2 — Classifier (Trace Transformer)

**Purpose:** decide what kind of workload each one is.

**Input:** the token sequences from Tier 1.

**Output:** per workload, a class, a confidence (the probability of that class) and a margin
(gap to the second-best class).

**Stabiliser:** raw classes can flicker from cycle to cycle. A workload's class only changes
when the new class wins 2 cycles in a row, or immediately if its confidence is above 0.8.
The *stable* class is what the rest of the system uses.

### Tier 3 — Fingerprinter (beta-VAE)

**Purpose:** summarise the state of the whole disk and judge whether it is familiar.

**Input:** the 60 system statistics.

**Output:**

- a 32-number **fingerprint** (a compressed description of the current load);
- a **reconstruction error** — how badly the model reproduces this input; a high value means
  "I have not seen anything like this";
- the **distance to the nearest of 8 known load patterns** (Mahalanobis distance to k-means
  clusters);
- an **out-of-distribution (OOD) flag** if either value exceeds the 99th percentile seen on
  validation data;
- a predicted next-cycle P99 (this prediction turned out not to be usable — Section 13).

The fingerprint is "not ready" until 256 requests have been seen.

### Tier 4 — Guard

**Purpose:** decide how far to trust the models this cycle. Pure rules, no model. This is the
safety mechanism.

**Input:** whether models are available, how many requests have been seen, the OOD flag,
mean classifier confidence, class diversity, and change-detector alarms.

**Output:** one of three modes, with a logged reason.

| Mode | Meaning |
|---|---|
| FULL | Use the policy network's priorities |
| CLASS_ONLY | Use only the fixed class-to-priority table |
| BYPASS | Change nothing: plain `mq-deadline` |

Rules, checked in order (the first that applies decides):

1. No model available → BYPASS.
2. Fewer than 256 requests seen (cold start) → CLASS_ONLY.
3. Change detector alarm (a Page-Hinkley test on requests/s, mean size and read share
   detects a sudden workload shift) → CLASS_ONLY for 2 cycles, and the Observer's windows are
   reset.
4. All active workloads in one class for 5 cycles → CLASS_ONLY; but if **only one workload**
   has used the device in those cycles → BYPASS (priorities could then only reorder that
   workload's own requests).
5. Models unreachable but the classifier still works → CLASS_ONLY.
6. Fingerprint not ready → CLASS_ONLY.
7. Unfamiliar situation (OOD) → BYPASS if mean confidence < 0.6, else CLASS_ONLY.
8. No policy output → CLASS_ONLY.
9. Otherwise → FULL.

**Hysteresis:** moving to a more aggressive mode needs the same target for 3 consecutive
cycles; moving to a safer mode is immediate.

**Safety cap:** if more than 60% of workloads would be P0, all P0 are demoted to P1.

### Tier 5 — Policy

**Purpose:** choose a priority for each workload.

**Input:** per workload, 38 numbers = the 32-number fingerprint + the class as five 0/1
values + the confidence.

**Output:** a priority P0–P3.

| Guard mode | Where the priority comes from |
|---|---|
| FULL | The policy MLP |
| CLASS_ONLY | The class map: latency-critical → P0, interactive → P1, throughput → P2, maintenance → P3, system → P3 |
| BYPASS | Everyone back to P2 |

### Tier 6 — Actuator

**Purpose:** apply the priorities.

**Input:** the priorities. **Output:** only the *changed* priorities are sent to the
scheduler. In the simulation this sets the workload's priority in the simulated
`mq-deadline`. On a live Linux system the same step would call `ioprio_set` / cgroup
`io.weight` (documented but not implemented — "Track B").

### Tier 7 — Feedback

**Purpose:** measure and protect.

**Input:** the requests that finished this cycle. **Output:** per-request latency records;
the cycle's P99; **starvation promotion** (a workload with a request waiting longer than
500 ms is promoted one priority level in the next cycle); a buffer of unfamiliar system
states for possible retraining.

### Overhead of the seven tiers

Measured in the simulation (Python, CPU only):

| Tier | Mean time per cycle |
|---|---|
| 1 Observer | 4.1 ms |
| Model inference (Tiers 2, 3, 5) | 8.7 ms |
| 2 Classifier logic | 0.03 ms |
| 3 Fingerprinter logic | 0.01 ms |
| 4 Guard | 0.13 ms |
| 5 Policy logic | 0.04 ms |
| 6 Actuator | 0.31 ms |
| 7 Feedback | 1.13 ms |
| **Total** | **14.5 ms of each 500 ms cycle (about 3%)** |

---

## 9. The three models and how they are trained

Training is sequential, because each model consumes the previous one's output:
**classifier → VAE → policy**.

### 9.1 Trace Transformer (Tier 2)

**Architecture:** a causal ("GPT-style") Transformer.

- Each request = 4 tokens; their embeddings are summed, plus a position embedding.
- 2 layers, 4 attention heads, model width 64, feed-forward width 128, dropout 0.1.
- *Causal* means each position can only look at earlier requests.
- Two kinds of output head: four heads predicting the *next request's* tokens, and one head
  on the last position predicting the *class*.
- **74,345 parameters** — tiny, so it runs in milliseconds on a CPU.

**Training data:** 238,737 sampled sequences (at most 2,000 per workload per day), of which
122,655 have a class label.

**Step 1 — generative pre-training.** The model learns to predict the next request from the
ones before it. No labels are needed. 4 epochs on 117,170 training sequences.

| Token field | Next-request accuracy (model) | Always guessing the most common value |
|---|---|---|
| op | 98.2% | 45.2% |
| size | 83.2% | 43.2% |
| jump | 54.1% | 29.9% |
| gap | 69.2% | 45.0% |

Prediction loss: 2.78 nats for the model against 5.94 for the guess. The model clearly learns
the structure of request streams.

**Step 2 — fine-tuning.** All weights are trained on the class labels (class-weighted
cross-entropy, plus a small share of the next-request loss), with early stopping on
validation macro-F1.

**Quality on the test period (43,023 labelled windows):**

| Measure | Result | Target | |
|---|---|---|---|
| Macro-F1 | 0.927 | ≥ 0.85 | pass |
| Latency-critical recall | 0.892 | ≥ 0.90 | narrow miss |
| Macro-F1 on the held-out device | 0.925 | — | |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| latency-critical | 0.808 | 0.892 | 0.848 |
| interactive | 0.925 | 0.872 | 0.897 |
| throughput | 0.944 | 0.995 | 0.969 |
| maintenance | 0.868 | 0.990 | 0.925 |
| system | 0.997 | 0.990 | 0.993 |

**Two honest findings about pre-training:**

- A *linear probe* (the pre-trained model frozen, only a linear layer trained on top) reaches
  macro-F1 0.78 — the generative step alone already separates workload types fairly well.
- But the final accuracy is the same with or without pre-training (validation macro-F1 0.903
  with, 0.908 without). **Pre-training does not improve classification here.**

**Random Forest baseline.** A Random Forest on the 12 features of the same rows scores
macro-F1 0.9997. That is *not* evidence that it is better: the labels are computed from those
same 12 features, so the forest simply re-learns the rules. The Transformer never sees the
features — only raw requests — so its 0.927 measures how well request sequences alone reveal
the workload type. The two agree on 94.7% of test rows. (And end to end, the Transformer
gives better results than the Random Forest — Section 12.4.)

### 9.2 beta-VAE (Tier 3)

**Architecture:** encoder 60 → 128 → 64 → (mean 32, log-variance 32); decoder 32 → 64 → 128
→ 60; an auxiliary head 32 → 32 → 1 predicting the next cycle's P99.

**Training:** loss = reconstruction error + β × KL divergence + λ × prediction error;
β warms up from 0 to 0.5 over 20 epochs; trained on 160,000 cycles of system statistics.
Afterwards, k-means (8 clusters) is fitted on the fingerprints and the OOD thresholds are set
at the 99th percentile on validation data.

**Quality:**

| Measure | Result | Target | |
|---|---|---|---|
| Active latent units | 7 of 32 | ≥ 16 | missed |
| Next-cycle P99 prediction (R²) | 0.011 | ≥ 0.5 | missed |
| Cluster separation (silhouette) | 0.645 | ≥ 0.3 | pass |
| Flagged as unfamiliar, test period | 0.8% | — | |
| Flagged as unfamiliar, held-out device | 0.7% | — | |

The near-zero R² means the next cycle's tail latency is essentially unpredictable from the
current disk statistics on this data. The clustering and the anomaly check work.

A second variant, `vae_plain` (β = 0, no prediction head), is trained for the ablation.

### 9.3 Policy MLP (Tier 5) and its labels

The policy needs examples of "the right priority". There is no such ground truth, so it is
produced by **counterfactual ("what-if") simulation**:

1. Replay a device with every workload at its class-map priority.
2. At a sampled cycle, **snapshot** the simulator.
3. For the chosen workload, try each priority P0–P3 in turn (everyone else unchanged) and
   simulate 2 seconds ahead; also simulate a reference with everyone at P2.
4. Score each trial with a cost:

   ```
   cost = Σ over classes ( weight × P99 slowdown of that class )  +  5 × share of starved requests
   weights: latency-critical 0.40, interactive 0.25, throughput 0.15, maintenance 0.10, system 0.10
   ```

   Maintenance and system I/O are treated as **delay-tolerant**: their slowdown only counts
   once it exceeds 3×. A request is "starved" if it waits more than 500 ms.
5. The label is the class map's priority, **unless another priority lowers the cost by more
   than 0.02**; then the best one wins.

50,000 such examples were generated. In 82.9% of them the disk was not contended and every
priority gave the same result. The label differs from the class map in 2.7% of cases.

**Architecture and training:** 38 → 64 → 32 → 4; trained on 38,783 examples, validated on
11,217.

**Quality:** accuracy 0.923, macro-F1 0.852 on validation. By workload class: latency-critical
74%, interactive 85%, throughput 82%, maintenance 97%, system 99%.

---

## 10. The end-to-end pipeline (14 stages)

One command, `python -m critiq.cli run-all`, runs everything and can be resumed after an
interruption. Times are as measured on the project laptop (16 GB RAM, CPU only).

| # | Stage | Input → Output | Time |
|---|---|---|---|
| 1 | `check` | Raw files present; Hugging Face login works | seconds |
| 2 | `parse` | Raw CSV → one clean table per volume | 14 min |
| 3 | `devices` | Volumes → shared devices | 2 min |
| 4 | `calibrate` | Volumes → fitted disk parameters and a fidelity report | 3 min |
| 5 | `features` | Devices → 12 features per workload per cycle | 55 min |
| 6 | `push1` | Sampled sequences + labels → Hugging Face dataset repo | 6 min |
| 7 | `train_clf` | Sequences → Trace Transformer (and Random Forest baseline) | 15 min |
| 8 | `labels` | Classifier + devices → class tables, system statistics, priority labels | 35 + 18 min |
| 9 | `push2` | System statistics + priority labels → dataset repo | < 1 min |
| 10 | `train_vae` | System statistics → beta-VAE | 6 min |
| 11 | `train_mlp` | Priority labels → policy MLP | 1 min |
| 12 | `deploy` | Models → REST API on a Hugging Face Space | *skipped* (needs a paid plan) |
| 13 | `pull` | Hugging Face → the exact model files used for experiments | < 1 min |
| 14 | `research` | Everything → experiments, tables, figures, `SUMMARY.md` | 15–25 min |

The training steps exist as notebooks (`critiq-colab/notebooks/01…04`) so they can run in
Google Colab; `run-all` executes the same notebooks locally as scripts.

**Where things live on Hugging Face (account `CipherSmit`):**

| What | Repository |
|---|---|
| Prepared data (private) | `CipherSmit/critiq-v2-data` |
| Trained models | `CipherSmit/critiq-v2-models` — folders `seq/`, `rf/`, `vae/`, `vae_plain/`, `mlp/` |
| REST API | `CipherSmit/critiq-v2-api` — **not deployed**: Hugging Face requires a paid PRO subscription for a Docker Space on this account |

---

## 11. How the system is evaluated

### 11.1 Arms compared

| Arm | Scheduler | Priorities set by |
|---|---|---|
| `noop`, `kyber`, `bfq` | those schedulers | nobody (defaults) |
| `mq_deadline` | mq-deadline | nobody — **the baseline** |
| `static_map` | mq-deadline | Tiers 1–2 plus the fixed class table, always |
| `critiq` | mq-deadline | all seven tiers |

### 11.2 Fairness of the comparison

- Every arm replays the **same requests on the same simulated device**.
- Every arm is scored on the **same class tags**: each request's class is fixed beforehand
  from a default-priority replay, so "latency-critical P99" means the same requests in every
  arm.
- All windows come from the **test period** (the last 15% of the week, never used for
  training or tuning), plus the held-out device.

### 11.3 Experiments

| Experiment | Windows | Question |
|---|---|---|
| `main_comparison` | 10-minute windows from the **busiest 10%** of each device's test period; 10 per device = 50 | Does CritiQ help when requests compete? |
| `typical_load` | 50 **randomly chosen** 10-minute windows | What does it cost or gain when the disk is not busy? |
| `ablations` | The same 50 busy windows | Which parts of CritiQ matter? |
| `robustness` | Stress tests | Is CritiQ ever more than 2% worse than the baseline? |
| `tuning` | Busy windows of the **validation** period | Used only for design decisions |

Why busy windows for the headline: a prioritiser can only make a difference while requests
are queueing. Random windows are mostly quiet and are reported separately.

### 11.4 Statistics

- For each window, the change is computed against plain `mq-deadline` *in that same window*
  (a paired comparison).
- Reported: median and mean change, number of windows better and worse, and the **Wilcoxon
  signed-rank test** (the probability that such a consistent pattern arises by chance).

---

## 12. Results

### 12.1 Headline: latency-critical P99 in busy periods (50 windows)

| Scheduler | Median | Mean | Better | Worse | Best window | Worst window | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| mq-deadline + CritiQ | **−4.7%** | **−10.5%** | 43 | 4 | −43% | +3.5% | 2.6 × 10⁻⁶ |
| mq-deadline + static class map | **−6.6%** | **−12.3%** | 47 | 1 | −52% | +6.8% | 2.9 × 10⁻⁸ |

### 12.2 Who gains and who pays (CritiQ vs plain mq-deadline, P99 per window)

| Request class | Median change | Mean change | Windows better / worse |
|---|---|---|---|
| latency-critical | −4.7% | −10.5% | 43 / 4 |
| interactive | −3.0% | −3.5% | 39 / 8 |
| throughput | −0.0% | +2.1% | 23 / 12 |
| maintenance | +5.6% | +29.4% | 6 / 29 |
| system | +18.9% | +114.8% | 4 / 45 |
| all requests | +0.6% | +5.2% | 15 / 35 |

Urgent I/O gets faster; background I/O gets slower; the total work is unchanged. The large
mean for the system class comes from a few windows where it was delayed badly (worst
+3,754%).

### 12.3 Other results

**Other schedulers** (latency-critical P99 against plain mq-deadline, median over 50
windows): `noop` +103%, `kyber` +160%, `bfq` +111%. In this simulator `mq-deadline` is far
ahead of the others because it sorts requests by disk position.

**Typical load** (random windows): latency-critical P99 median 0.0%, mean −3.6%; better in
24 windows, worse in 2. When the disk is not contended, CritiQ changes little.

### 12.4 Ablations (latency-critical P99 vs plain mq-deadline, 50 busy windows)

| Variant | Median | Mean | Better / worse | Worst window |
|---|---|---|---|---|
| CritiQ (full) | −4.7% | −10.5% | 43 / 4 | +3.5% |
| Static class map only | −6.6% | −12.3% | 47 / 1 | +6.8% |
| Without the Guard | −4.9% | −8.2% | 42 / 5 | **+97%** |
| Without the VAE | −4.9% | −8.6% | 45 / 3 | **+97%** |
| Plain autoencoder instead of beta-VAE | −0.5% | −3.7% | 30 / 11 | +22% |
| Only one statistics window | −4.8% | −10.0% | 43 / 4 | +38% |
| Without the change detector | −5.0% | −10.7% | 44 / 3 | +2.2% |
| Guard's original "bypass when homogeneous" rule | −4.1% | −8.7% | 40 / 5 | +2.2% |
| Random Forest instead of the Transformer | −2.7% | **+4.0%** | 37 / 10 | **+419%** |

Reading this table:

- **The Transformer beats the Random Forest end to end**, even though the forest matches the
  label rules almost perfectly.
- **The Guard and the VAE are a safety layer.** Removing either leaves the typical result
  unchanged but lets one window become 97% worse.
- **The full learned policy does not beat the plain class map.**

### 12.5 Robustness

| Test | Windows | Result |
|---|---|---|
| Cold start (first 10 s) | 5 | pass (never worse) |
| Unseen device (`mix_c`) | 10 | pass (worst ratio 0.991) |
| Homogeneous (one workload alone) | 50 | pass, 50 / 50 (CritiQ bypasses 91% of the time) |
| Complex mix (all devices merged) | 10 | pass |
| Sudden shift | 0 | **not run** — no suitable segment found |
| All-critical | 0 | **not run** — no suitable segment found |
| Simulator fidelity | 8 volumes | **fail** (see Section 6.4) |

---

## 13. Missed targets and limitations

**Targets that were missed:**

| Target | Result | Required |
|---|---|---|
| Classifier latency-critical recall | 0.892 | 0.90 |
| VAE active units | 7 | 16 |
| VAE next-cycle P99 prediction (R²) | 0.011 | 0.5 |
| Simulator correlation with recorded latencies | ≤ 0.21 | 0.85 |

**Limitations:**

1. **Simulation, not a live kernel.** The schedulers are approximations of the Linux ones.
   The live actuator ("Track B") is a documented stub.
2. **The disk model does not match the recorded latencies.** Results are relative
   comparisons on one simulated device, not real-world milliseconds.
3. **Shared devices are a modelling choice.** The volumes were recorded on separate storage.
4. **Classes are rule-defined**, not ground truth about applications.
5. **The held-out device reuses volumes** that also appear on training devices, in a new
   combination. It is an unseen mix, not unseen workloads.
6. **Only 8 volumes from 3 servers.** FIU and Alibaba traces could not be obtained.
7. **Assumed parameters.** The label cost's tolerance (3×) and minimum gain (0.02), the array
   sizing rule and several scheduler parameters are assumptions, marked as such in the config.
8. **The REST API is not deployed** (needs a paid Hugging Face plan), so the remote-versus-
   local consistency experiment was not run. The API code is covered by in-process tests.
9. **Two robustness tests found no suitable segments** and are reported as not run.

---

## 14. Design decisions and why they were made

| Decision | Why |
|---|---|
| Shared devices instead of one volume per disk | Alone, a volume never competes; prioritisation would have nothing to decide |
| CritiQ drives `mq-deadline`, not BFQ | A go/no-go test showed plain mq-deadline far ahead of BFQ in this simulator; priorities on BFQ could never win |
| Priority classes added to the simulated mq-deadline | Real Linux has them; this makes baseline and CritiQ use the *same* scheduler, differing only in priorities |
| Transformer instead of Random Forest | Differs from the inspiration paper; reads raw sequences rather than the features the labels are computed from |
| Headline measured on the busiest 10% of windows | Scheduling can only matter under contention; random windows are reported separately |
| Background classes are delay-tolerant in the label cost | Otherwise their large relative slowdown outweighs any gain for urgent I/O and the cheapest policy is to never prioritise |
| Labels default to the class map | With "do nothing" as the default, the per-cycle best priority was mostly unpredictable noise |
| Guard counts workloads, not I/O volume, for homogeneity | With I/O-volume weighting the Guard switched CritiQ off in 42% of the busiest cycles, exactly when a small urgent workload was competing with a heavy one |
| Guard applies the class map when workloads share a class; bypasses when only one workload is present | Chosen on validation-period windows; the single-workload exception fixed a failing safety test |
| All design choices validated on the validation period | Keeps the test-period results free of tuning |

---

## 15. Problems met during the work and how they were solved

| Problem | Cause | Fix |
|---|---|---|
| Out-of-memory crash while parsing | The project sat in a OneDrive folder; OneDrive used 26 GB trying to sync the traces | Moved the project outside OneDrive |
| Feature extraction would have taken hours | A lookup re-copied the whole trace every cycle | Integer lookup; a 4-million-request trace went from 40+ minutes to 2.5 minutes with identical output |
| Results would have been meaningless | One workload per device | Shared devices (Section 5) |
| Priorities could not beat the baseline | BFQ was the base scheduler | Switched to priority classes on mq-deadline |
| Out-of-memory in the label stage | One worker per trace, each holding a whole trace; a million tiny tables per trace | Bounded parallelism, numeric-only loading, array slices; stage made resumable |
| Upload failed after 47 minutes | Uplink of about 95 KB/s | Upload only the sampled training data; retries |
| First labels were 87% "idle" | Ties went to the least aggressive priority; background slowdown dominated the cost | Reworked cost and tie-break (Section 9.3) |
| CritiQ barely acted | Guard bypassed 42% of busy cycles | Guard homogeneity rule fixed (Section 14) |
| Empty "busy" windows | 32-bit integer overflow on Windows | 64-bit indices |
| A lone workload got 11.8% worse | Its own requests were split across priority classes | Guard bypasses when only one workload is present |
| API could not be deployed | Docker Spaces need a paid plan on this account | Run with `--no-deploy`; documented |

---

## 16. How to run everything

All commands are run from `critiq-main/`.

**Install:**

```bash
python -m pip install -e .
```

**Log in to Hugging Face once** (paste a *Write* token at the prompt; never share it):

```bash
python -c "from huggingface_hub import login; login(token=input('Paste token: ').strip(), add_to_git_credential=False)"
```

**Run the whole pipeline** (resumable; re-run the same command after any interruption):

```bash
python -m critiq.cli run-all --no-deploy
```

**See which stages are done:**

```bash
python -m critiq.cli run-all --status
```

**Show the project in the terminal** (dataset → every tier's input and output → results).
The walkthrough needs two extra packages, installed once:

```bash
python -m pip install -e ".[demo]"
```

For a live presentation, pause after every section (press Enter to go on):

```bash
python -m critiq.cli demo --step
```

It has eleven sections, each with the same layout (what it does, INPUT, PROCESS, OUTPUT, a real
sample, and what comes next):

| Section | Shows |
|---|---|
| 0 | Overview: the problem, the seven tiers, the 14 pipeline stages and their state |
| 1 | The dataset: every volume, five raw lines next to the same five parsed rows |
| 2 | Shared devices, the time split, a 10-second slice of interleaved workloads |
| 3 | The disk model, the schedulers, the priority mapping, the calibration result |
| 4 | Tier 1 Observer on one real cycle: raw requests → 12 features, tokens, 60 statistics |
| 5 | Tier 2 Classifier: the model, next-request prediction, class probabilities, test quality |
| 6 | Tier 3 Fingerprinter: the 32-number fingerprint, familiarity checks, a map of fingerprints |
| 7 | Tier 4 Guard: the nine rules and which one decided, the mode over the whole window |
| 8 | Tiers 5–7: policy input and output, priority changes, feedback, labels, overhead |
| 9 | Results against plain mq-deadline: headline, per-window chart, who pays, ablations, robustness |
| 10 | Summary on one screen |

| Option | Effect |
|---|---|
| `--step` | Pause after every section |
| `--section 9` | Show one section; also a range `--section 4-8` or a list `--section 1,9` |
| `--list` | List the sections and exit |
| `--no-live` | Simulate nothing: saved results, and the window saved by the last live run (about 10 s) |
| `--device srv_prn` | Walk through another shared device (default `mix_b`) |
| `--seed 43` | Walk through another busy window of that device |
| `--plain` | ASCII only, no colour (for a terminal that cannot show Unicode, or for copying into a document) |
| `--save-figures` | Also write the charts as PNG to `research/results/figures/demo/` |

A live run replays one 10-minute busy window three times (plain mq-deadline, the class map,
CritiQ) and takes about one minute; the window is then kept in `data/demo/`, so `--no-live`
can show the same cycle again without simulating. The walkthrough only reads the project: it
changes no model, configuration or saved result, and anything missing is reported with the
command that regenerates it.

**Open the dashboard:**

```bash
python -m streamlit run app/simulation_dashboard.py
```

**Run the tests:**

```bash
python -m pytest -q
```

**Useful single commands:**

| Command | What it does |
|---|---|
| `python -m critiq.cli parse` | Parse raw traces |
| `python -m critiq.cli devices` | Build shared devices |
| `python -m critiq.cli features` | Extract features |
| `python -m critiq.cli labels relabel` | Re-derive priority labels for new cost settings, without simulating |
| `python -m critiq.cli experiment main_comparison --jobs 8` | Run one experiment |
| `python -m critiq.cli calc all` | Regenerate tables, figures and the summary |
| `python -m critiq.cli run-all --restart-from <stage>` | Redo from a stage |

**Where the results are:**

| File | Content |
|---|---|
| `research/reports/SUMMARY.md` | Full results, missed targets, limitations |
| `research/results/tables/` | Every table as CSV and Markdown |
| `research/results/figures/` | 15 figures as PNG and PDF |
| `research/results/model_reports/` | Each model's metrics |

---

## 17. Repository layout

```
CritQ/
├── PROJECT_DOCUMENTATION.md      this document
├── CLAUDE.md                     handover notes (state, decisions, machine-specific notes)
├── CRITIQ_V2_CLAUDE_CODE_PROMPT.md   the original specification
├── critiq-colab/                 model code, training notebooks, the REST API
│   ├── critiq_models/            architectures, token/feature definitions, model loading
│   ├── notebooks/                01 classifier, 02 VAE, 03 policy, 04 deploy
│   ├── hf_space/                 FastAPI service
│   └── tools/build_notebooks.py  generates the notebooks
└── critiq-main/                  everything else
    ├── configs/default.yaml      every setting
    ├── critiq/
    │   ├── parsers/              raw trace → clean table
    │   ├── devices.py            shared devices
    │   ├── sim/                  disk model, engine, schedulers, calibration
    │   ├── tier1_observer/       features, tokens, system statistics
    │   ├── tier2_classifier/     classifier wrapper + stabiliser
    │   ├── tier3_fingerprinter/  VAE wrapper
    │   ├── tier4_guard/          Guard, change detector, class diversity
    │   ├── tier5_policy/         policy
    │   ├── tier6_actuator/       simulated actuator, live stub
    │   ├── tier7_feedback/       latency records, starvation promotion
    │   ├── inference/            local and remote model clients
    │   ├── labeling/             class rules, training sequences, priority labels
    │   ├── hub/                  Hugging Face upload / download
    │   ├── pipeline.py           the 500 ms cycle wiring Tiers 1–7
    │   ├── experiments.py        experiment runner
    │   ├── run_all.py            the 14-stage pipeline
    │   ├── demo/                 terminal walkthrough (`critiq demo`)
    │   └── cli.py                command line
    ├── app/simulation_dashboard.py
    ├── research/                 experiments, calculation scripts, results, reports
    └── tests/                    automated tests (synthetic fixtures only)
```

---

## 18. Questions a reviewer is likely to ask

**Is this tested on a real Linux system?**
No. It is a trace-driven simulation: real requests, simulated disk and scheduler. The live
actuator is a documented stub.

**How realistic is the simulator?**
The disk model does not reproduce the latencies recorded in the traces (correlation ≤ 0.21
against a target of 0.85). So the numbers are comparisons between schedulers on the same
simulated device, not real-world latencies. This is stated in the report.

**Why combine volumes that were recorded on different storage?**
Because prioritisation only means something when workloads compete. The volumes are replayed
at their real recorded times, so their overlap is real; sharing one device is the assumption.

**The improvement is only about 5%. Is that significant?**
It is statistically significant (better in 43 of 50 windows, p ≈ 2.6 × 10⁻⁶) and practically
modest. The best window improved by 43%; many windows have little contention to resolve.

**Your fixed table does better than your full system. What is the learned policy for?**
On this data it does not add speed. Together with the Guard it acts as a safety layer: without
the Guard or the VAE, one window became 97% worse. This is reported as a finding.

**Why does the Random Forest have 99.97% accuracy and the Transformer only 92.7%?**
The labels are rules computed from the same 12 features the forest reads, so it re-learns the
rules. The Transformer sees only raw requests. End to end, the Transformer performs better.

**Where is the generative AI?**
The Transformer is pre-trained to predict the next request, the same self-supervised
objective as language models; the VAE is a generative model too. Honestly reported: the
pre-training learns request structure but does not improve classification accuracy here.

**Is the gain free?**
No. Background I/O is slowed (system-class P99 +19% at the median). Total throughput is
unchanged.

**How do you know you did not tune on the test set?**
Design choices were made on the validation period (the `tuning` experiment). One exception is
documented: the single-workload bypass rule was added after a test-period safety check failed.

---

## 19. Glossary

| Term | Meaning |
|---|---|
| Actor / workload | One stream of requests; here, one server volume |
| Arm | One configuration being compared in an experiment |
| BYPASS / CLASS_ONLY / FULL | The Guard's three modes |
| Class map | The fixed table from workload class to priority |
| Cycle | One 500 ms round of the seven tiers |
| Fingerprint | The VAE's 32-number summary of the disk's state |
| IOPS | I/O requests per second |
| Latency | Time from a request's arrival to its completion |
| Macro-F1 | Classification quality averaged equally over classes (1 = perfect) |
| mq-deadline | The Linux I/O scheduler used as baseline and as CritiQ's base |
| OOD (out-of-distribution) | A situation unlike anything seen in training |
| P50 / P95 / P99 | The latency within which 50% / 95% / 99% of requests finish |
| P0–P3 | CritiQ's priorities: P0 most urgent, P2 default, P3 background |
| Recall | Of the true cases of a class, the share that was found |
| Shared device | Several volumes replayed together on one simulated disk array |
| Starvation | A request waiting too long because others keep going first |
| Token | A small integer describing one aspect of a request |
| Trace | A recording of real disk requests |
| Wilcoxon signed-rank test | A statistical test for paired comparisons; a small p means the pattern is unlikely to be chance |
