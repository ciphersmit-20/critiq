# CritiQ v2 — The Terminal Walkthrough, Explained Step by Step

A presenter's guide to `python -m critiq.cli demo`. For every screen it says what is shown,
how to read each number, what was done and why, why that choice and not another, what to say,
and which questions the panel may ask, with answers.

Companion to `PROJECT_DOCUMENTATION.md` (the full write-up). Read this guide with the
walkthrough open next to it.

---

## Contents

- [A. Before you present](#a-before-you-present)
- [B. The words you need](#b-the-words-you-need)
- [Step 0 — Overview](#step-0--overview)
- [Step 1 — The dataset](#step-1--the-dataset)
- [Step 2 — Shared devices and the time split](#step-2--shared-devices-and-the-time-split)
- [Step 3 — Simulator and schedulers](#step-3--simulator-and-schedulers)
- [Step 4 — Tier 1, Observer](#step-4--tier-1-observer)
- [Step 5 — Tier 2, Classifier](#step-5--tier-2-classifier-trace-transformer)
- [Step 6 — Tier 3, Fingerprinter](#step-6--tier-3-fingerprinter-beta-vae)
- [Step 7 — Tier 4, Guard](#step-7--tier-4-guard)
- [Step 8 — Tiers 5 to 7, Policy, Actuator, Feedback](#step-8--tiers-5-to-7-policy-actuator-feedback)
- [Step 9 — Results](#step-9--results)
- [Step 10 — Summary](#step-10--summary)
- [C. The hardest questions, with answers](#c-the-hardest-questions-with-answers)
- [D. Numbers to remember](#d-numbers-to-remember)

---

## A. Before you present

### The command

Run from `C:\Users\Smit\Major_critq\CritQ\critiq-main`, in a terminal at least 120 columns wide:

```bash
python -m critiq.cli demo --step
```

`--step` pauses after every section until you press Enter. If anything goes wrong on the day,
this version simulates nothing and takes about ten seconds:

```bash
python -m critiq.cli demo --no-live --step
```

To jump to one screen, for example when a professor asks to see the results again:

```bash
python -m critiq.cli demo --no-live --section 9
```

### What is live and what is saved

The panel may ask "is this running now, or are these stored numbers?". The honest answer has
two parts.

| Sections | Where the numbers come from |
|---|---|
| 0, 1, 2, 3 | Read from the project's files as you watch: the parsed traces, the config, the pipeline's state file. Nothing is simulated. |
| 4, 5, 6, 7, 8 | **Live.** One real 10-minute busy window is replayed three times through the simulator (plain mq-deadline, the class map, CritiQ), about 30 seconds. One 500 ms cycle from that replay is then shown tier by tier. With `--no-live` the same window is loaded from the last live run instead, and the screen says "saved window". |
| 9, 10 | Read from the saved experiment results: 50 windows replayed under every arm. Producing them took the pipeline 15 to 25 minutes, so they are not recomputed during the demo. |

Every number on every screen comes from a file or a live object. Nothing is typed into the
demo by hand.

### The layout every screen shares

```
Overview > Dataset > Devices > Simulator > [Observer] > Classifier > ...     <- where you are
======================================================================
 STEP 4 / 10 - TIER 1 - OBSERVER (measures each workload)
======================================================================
 What it does : one sentence
 INPUT        : what goes into this step
 PROCESS      : what the step does to it
 OUTPUT       : what comes out, and where it goes
----------------------------------------------------------------------
 ... a real sample: the actual input and the actual output ...
----------------------------------------------------------------------
 -> Next: which step uses this output
```

Use this layout when you speak: for each step say what goes in, what happens, what comes
out, and point at the sample.

### What the colours mean

| Colour | Meaning |
|---|---|
| Green | Better than the baseline, or a target that was met |
| Red | Worse than the baseline |
| Amber, with a warning triangle | An honest caveat: a missed target or a limitation. These are there on purpose. |
| Cyan | Headings and the current step |

### The numbers in this guide

The sample values quoted in Steps 4 to 8 are from the default run: device `mix_b`, seed 42.
The simulation is deterministic, so you will see the same cycle every time. With another
device or seed (`--device srv_prn --seed 43`) those five screens show another cycle; Steps 0
to 3, 9 and 10 do not change.

### A possible timing (about 12 minutes)

| Steps | Time | What to stress |
|---|---|---|
| 0 | 1 min | The problem and the seven-tier loop |
| 1, 2, 3 | 3 min | Real data, why workloads must share a device, how the comparison is made fair |
| 4 to 8 | 4 min | One real cycle: raw requests in, priorities out |
| 9 | 3 min | The headline, who pays, the ablation table |
| 10 | 1 min | Three closing lines |

### The project in four sentences

Several workloads share one disk, and the Linux `mq-deadline` scheduler treats their requests
alike, so an urgent request waits behind bulk work. Every 500 ms CritiQ recognises what each
workload is doing, using a small Transformer that reads raw request sequences, and tells
`mq-deadline` which workloads to serve first. Replaying real Microsoft Research server traces
through a simulator, urgent requests became faster than under plain `mq-deadline` in 43 of 50
busy windows, by 4.7% at the median. The gain is paid for by background work, and a simple
fixed table does about as well as the learned policy; both findings are reported.

---

## B. The words you need

| Word | Meaning |
|---|---|
| Request | One read or write sent to the disk: "read 4 KB at offset X" |
| Workload (actor) | One stream of requests. Here: one server volume, such as `prn_0` (print server, disk 0) |
| Latency | Time from a request's arrival to its completion: waiting plus service |
| P99 | The latency within which 99% of requests finished. Only the slowest 1% took longer. Lower is better. |
| Scheduler | The part of the operating system that chooses which waiting request the disk serves next |
| mq-deadline | The standard Linux scheduler for disks. The baseline, and the scheduler CritiQ controls. |
| Priority | P0 to P3. P0 is most urgent, P2 is the default, P3 is background. |
| Cycle | One 500 ms round of the seven tiers |
| Window | A 10-minute piece of a device's week, replayed for an experiment |
| Arm | One configuration being compared, such as "plain mq-deadline" or "mq-deadline + CritiQ" |
| Class | The kind of workload: latency-critical, interactive, throughput, maintenance, system |

---

## Step 0 — Overview

### What is on the screen

1. **A panel** with the problem, the idea and the question the project answers.
2. **The diagram** of the seven tiers as a loop, with what flows between them.
3. **A table of the 14 pipeline stages** with their status and the time each finished.
4. **An amber note** that the `deploy` stage was skipped.

```
   |   [1] OBSERVER  -- counts, no model ----------------------------------------------+
   |        | request tokens [n, 32, 4] + 12 features [n, 12]                    60 system statistics [60]
   |        v                                                                         v
   |   [2] CLASSIFIER  (Trace Transformer)                              [3] FINGERPRINTER  (beta-VAE)
   |        | class + confidence per workload                                         | fingerprint [32] + OOD flag
   |        +-------------------------------+-----------------------------------------+
   |                                        v
   |   [4] GUARD  -- rules ---------->  mode: FULL / CLASS_ONLY / BYPASS
   |   [5] POLICY  (MLP)  ----------->  priority P0..P3 per workload
   |   [6] ACTUATOR  ---------------->  mq-deadline class: real-time / best-effort / idle
   |   [7] FEEDBACK  ---------------->  latency per request, starvation promotion
   +---------------- repeat every 500 ms -+
```

### How to read the diagram

- Requests enter at the top. The Observer turns them into numbers.
- Two branches leave the Observer. The left branch describes **each workload** and goes to
  the Classifier. The right branch describes **the whole disk** and goes to the Fingerprinter.
- The numbers in square brackets are array shapes. `[n, 32, 4]` means: for each of *n*
  workloads, 32 requests, 4 numbers per request.
- Both branches meet at the Guard, which decides how much to trust the models. The Policy
  picks priorities, the Actuator applies them, the Feedback measures the result.
- The arrow on the left closes the loop: this repeats every 500 ms.

### What we did and why

| Choice | Why |
|---|---|
| Seven separate tiers | Each has one job and can be tested, replaced or switched off alone. The ablation table in Step 9 exists only because of this. |
| Three learned parts (tiers 2, 3, 5), four without a model | Measuring, safety rules and applying priorities must be predictable; only recognising patterns needs learning. |
| A 500 ms cycle | Short enough to react to a burst, long enough for a workload to issue several requests to measure. It is a design value in the config, not a tuned one. The whole cycle costs about 14.5 ms, 3% of it (Step 8). |
| One command for 14 stages | `run-all` is resumable: after any interruption the same command continues where it stopped. The table proves that every stage really ran, and when. |

### What to say

"Several workloads share one disk. The Linux scheduler treats them alike, so an urgent request
can wait behind bulk work. Our system runs this loop every half second: measure each workload,
classify it, check that the situation is familiar, decide how far to trust the models, choose
priorities and hand them to the scheduler. The table below shows that the whole pipeline was
run end to end on this laptop."

### Questions the panel may ask

**Why was `deploy` skipped?**
That stage publishes the models as a web API on a Hugging Face Space. Hugging Face requires a
paid plan for that kind of Space on our account. It does not affect any result: the
experiments load the same model files locally.

**Why are both a Classifier and a Fingerprinter needed?**
They answer different questions. The Classifier looks at one workload: "what kind is it?".
The Fingerprinter looks at the whole disk: "have we seen a situation like this before?". The
second answer is what lets the Guard refuse to trust the models when the situation is new.

**Is this a kernel module?**
No. It is a trace-driven simulation: real recorded requests, a simulated disk and scheduler.
The step that would call Linux (`ioprio_set`) is written as a documented stub. See Section C.

---

## Step 1 — The dataset

### What is on the screen

1. **The volume table:** one row per trace file.
2. **The TOTAL line.**
3. **Five raw lines** of one file, then **the same five requests after parsing**.
4. **A chart** of requests per hour over the week for three volumes.

```
trace file          workload   server role            file size     requests   reads   data moved
CAM-02-SRV-lvm0     proj_0     Project directories     233.0 MB    4,224,524     12%     164.5 GB
CAM-02-SRV-lvm1     proj_1     Project directories       1.3 GB   23,639,742     89%     833.2 GB
...
CAMRESISAA02-lvm0   prxy_0     Firewall / web proxy    658.8 MB   12,518,968      3%      61.0 GB
 TOTAL: 8 volumes, 3 servers - 5.2 GB of CSV - 95,179,296 requests - 2,799.7 GB moved - 7.0 days - 0 malformed rows
```

### How to read the volume table

| Column | Meaning |
|---|---|
| trace file | The file as downloaded |
| workload | The name used everywhere else: server + disk number. `prn_1` = print server, disk 1. |
| server role | What that server did at Microsoft Research |
| file size | Size of the raw CSV file |
| requests | Number of disk requests recorded in the week |
| reads | Share of those that are reads. The rest are writes. |
| data moved | Sum of the sizes of all requests |

What the data shows: the workloads are very different. `prxy_0` (web proxy) is 97% writes;
`proj_4` is 99% reads; `proj_2` alone moved 1,272 GB. That variety is what gives a classifier
something to recognise.

### How to read the transformation

```
 raw CSV lines  (Timestamp[100 ns ticks], Hostname, DiskNumber, Type, Offset, Size, ResponseTime):
   128166372024408453,proj,3,Write,118354370048,4096,1561
   128166372074564241,proj,3,Write,3209494016,20480,2087
 -> the same rows after parsing
    ts_us   actor_key      op      offset_bytes   size_bytes   resp_us
        0      proj_3   write   118,354,370,048        4,096     156.1
5,015,579      proj_3   write     3,209,494,016       20,480     208.7
```

Follow one line across:

- `128166372024408453` is a Windows timestamp: the number of 100-nanosecond ticks since the
  year 1601. Parsing subtracts the first timestamp and converts to microseconds, so time
  starts at 0. The second request arrives 5,015,579 microseconds, about 5 seconds, later.
- `proj,3` becomes the workload name `proj_3`.
- `Write` stays a write; offset and size are already in bytes.
- `1561` is the response time the real server measured, also in 100 ns ticks: 156.1
  microseconds. It is kept only to check the simulator (Step 3); the models never see it.

"0 malformed rows" means all 95,179,296 lines passed the checks. Bad rows would have been
counted and reported, not silently dropped.

### How to read the chart

One line per volume, hour 0 to hour 168 of the week. The height is the number of requests in
that hour. The lines are flat for long stretches and then jump: the load is **bursty**. This
matters twice. Scheduling only makes a difference during the bursts, and it is the reason the
headline result is measured on busy windows (Step 9).

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| MSR Cambridge traces | Real production servers, public (SNIA IOTTA repository), and a standard dataset in storage research (Narayanan et al., FAST 2008). The inspiration paper used synthetic data; real traces are a stronger basis. |
| 8 volumes from 3 servers | The full set is 36 volumes from 13 servers. These eight are the volumes the project obtained, and they were processed on a 16 GB laptop. Three servers with different roles give contrasting behaviour. More volumes are listed as future work. |
| Parse to Parquet tables, in chunks | One file is up to 1.6 GB of text. Reading it in chunks keeps memory bounded; a columnar table is then fast to load by time range. |
| Time rebased to 0, in microseconds | All volumes come from the same week, so a common clock lets them be replayed together later (Step 2). |
| Malformed rows counted | So that data cleaning cannot hide anything. The count is zero. |

### What to say

"This is the input: every disk request that eight volumes of three real Microsoft Research
servers made in one week, 95 million requests. Here are five lines exactly as they are in the
file, and here are the same five requests after parsing. The chart shows that the load comes
in bursts, which is when scheduling matters."

### Questions the panel may ask

**Why not use your own data or a synthetic generator?**
Synthetic workloads follow whatever distribution the author chooses, so a result on them
shows little. These are recordings of real servers. That is also a deliberate difference from
the inspiration paper.

**The traces are from 2007. Is that a problem?**
The hardware is old, but the question studied (several workloads competing for one device)
has not changed, and the traces are still widely used for scheduler and caching research. It
is a limitation that newer traces (Alibaba, FIU) could not be obtained.

**Does the trace say which application made each request?**
No. It has only time, server, disk, read or write, offset and size. That is why the workload
classes have to be defined by behaviour rules (Step 4).

**What is `resp_us` used for?**
Only to check how closely the simulated disk matches the real one. That check fails, and the
walkthrough says so in Step 3.

---

## Step 2 — Shared devices and the time split

### What is on the screen

1. **The device table:** which workloads are replayed together on which simulated disk array.
2. **The split bar:** how the week is divided into training, validation and test.
3. **A 10-second slice** of one device, showing requests of different workloads interleaved.

```
shared device   workloads on it                            requests   disks                                used for
mix_a           proj_0, prn_1, prxy_0                    27,976,903       2               train / validation / test
mix_b           proj_1, proj_4, prn_0, prxy_0            48,210,235       5               train / validation / test
mix_c           proj_2, proj_3, prn_0, prn_1, prxy_0     60,849,391       5   HELD OUT: test only, never trained on
srv_prn         prn_0, prn_1                             16,819,297       2               train / validation / test
srv_proj        proj_0, proj_1, proj_2, proj_3, proj_4   65,841,031       6               train / validation / test
```

### How to read the device table

| Column | Meaning |
|---|---|
| shared device | Name of one simulated disk array |
| workloads on it | The volumes replayed together on it |
| requests | Their requests added together |
| disks | How many disks the simulated array has |
| used for | Whether the models may learn from it |

`srv_proj` and `srv_prn` are whole servers (all volumes of one machine). `mix_a`, `mix_b`,
`mix_c` are consolidated mixes across servers, as on a shared storage box.

### How to read the split bar

```
    train 70% ------------------------------------------| validation 15% | test 15% ------|
   day 0 ------------------------------------------------------------------------ day 7
```

The first 70% of the week trains the models. The next 15% is used to stop training and to
check every design decision. The last 15% is touched only to report results.

### How to read the 10-second slice

Each row is one request with its time inside the slice and its workload. The point is that
the rows of different workloads alternate: they really do arrive at the same time. The
offsets look enormous (1,189,000,000,000 bytes) because each volume is given its own region
of the shared device, so `prxy_0` lives about 1.19 TB into it.

### What we did and why

This step fixes the most important problem found during the project.

**The problem.** Every MSR file is one volume recorded on its own storage. Replaying one
volume alone on its own simulated disk means it never competes with anything. There is
nothing to prioritise, every priority gives the same result, and CritiQ would have been
identical to the baseline. The first design did exactly that.

**The solution.** Replay several volumes together, at their recorded times, on one simulated
disk array. That is the situation the project is about.

| Choice | Why this, and not something else |
|---|---|
| Keep the recorded timestamps | All volumes were recorded in the same week. Keeping the real times means the overlap between workloads is real, not invented. |
| A separate byte range per volume | Two volumes must not appear to read each other's data; it would create false sequential patterns. |
| Number of disks from the load | The array gets the fewest disks that keep the 95th-percentile busiest 10-minute window at or below 90% utilisation. Too few disks and the device is overloaded all week (every scheduler looks terrible). Too many and nothing ever queues (every scheduler looks the same). |
| Split by time, not at random | Neighbouring seconds of a trace are almost identical. A random split would put near-copies of the test data into training and inflate every score. Splitting by time means the models are tested on the future. |
| One device held out completely (`mix_c`) | To test on a combination of workloads the models never saw during training. |

### What to say

"One volume alone has no competition, so there would be nothing to schedule. We replay
several volumes together on one simulated disk array, at the times they were really recorded.
The week is split by time: models learn from the first 70%, and every reported result comes
from the last 15% and from one device that was never used for training."

### Questions the panel may ask

**These volumes were on separate disks in reality. Is combining them cheating?**
It is a modelling choice and it is stated as a limitation. What is real: the requests and
their timing. What is assumed: that they share one device. Consolidating several servers onto
shared storage is what virtualisation and cloud storage do, so the scenario is realistic even
though this particular combination was not recorded.

**How did you choose which volumes go together?**
Two devices are whole servers. The three mixes combine volumes with different behaviour
(a read-heavy one, a write-heavy one, a bursty one) so that different classes meet on one
device. The lists are in `configs/default.yaml`.

**Is `mix_c` really unseen?**
It is an unseen *combination*. Its volumes also occur on training devices, during the
training period. So it tests a new mix, not new workloads. This is stated in the limitations.

**Why 70 / 15 / 15?**
A common convention. The important property is the order in time, not the exact shares.

---

## Step 3 — Simulator and schedulers

### What is on the screen

1. **The disk model:** how long one request takes.
2. **The scheduler table:** the four schedulers compared.
3. **The priority mapping:** how CritiQ's P0 to P3 become `mq-deadline` classes.
4. **The calibration table and two amber notes:** the simulator check that failed.

### How to read the disk model

```
   service time = seek + rotation + transfer
   seek      0.5 ms .. 8 ms, growing with the square root of the head's travel distance
   rotation  4.17 ms on average      transfer  size / 120 MB/s
   a request starting within 64 KB of where the head stopped is sequential: no seek, no rotation
   an array of n disks serves up to n requests at once, each on the disk whose head is nearest
```

- **Seek:** the head moves to the right track. A short move takes 0.5 ms, a move across the
  whole disk 8 ms.
- **Rotation:** the platter must turn until the data is under the head. At 7200 rpm one turn
  takes 8.33 ms, so on average half a turn: 4.17 ms.
- **Transfer:** the data itself, at 120 MB per second.
- **Sequential:** if a request starts where the previous one ended, the head is already
  there. That is why the *order* of requests matters so much on a disk.

So a random 4 KB read costs about 5 to 12 ms, and a sequential one a small fraction of a
millisecond. Latency = this service time + the time spent waiting in the queue.

### How to read the scheduler table

| Scheduler | How it picks | Role |
|---|---|---|
| noop | First come, first served | Baseline |
| mq-deadline | Sorted by disk position, like a lift serving floors in order; every request also has a deadline (500 ms for reads, 5 s for writes) so none waits forever; three priority classes | **The baseline to beat, and the one CritiQ drives** |
| kyber | Throttles request types to latency targets | Baseline |
| bfq | Shares the disk fairly between workloads by weight | Baseline |

### How to read the priority mapping

```
P0                real-time (served first)
P1                best-effort (the default)
P2  (default)     best-effort (the default)
P3                idle (served when nothing else waits)
```

`mq-deadline` has had three priority classes since Linux 5.14. It serves all waiting
real-time requests before best-effort ones, and idle ones only when nothing else waits. A
request of a lower class that has waited 10 seconds is served anyway, so nothing starves.

The key sentence on the screen: **with every workload at P2 this is exactly plain
mq-deadline.** So the baseline and CritiQ use the *same* scheduler and the *same* disk. The
only difference is which priority each workload has. That is what makes the comparison fair.

### How to read the calibration table

Each row is one volume. The simulator's service time for each request was compared with the
response time the real server recorded.

| Column | Meaning |
|---|---|
| Pearson correlation | 1.0 = the simulated times rise and fall exactly with the real ones; 0 = no relation |
| Spearman | The same idea using ranks instead of values |
| meets target | The target was 0.85 |

All eight rows fail, with correlations between −0.17 and +0.21.

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| Simulation, not a real kernel | A real test needs a kernel change, root access and dedicated hardware, and can never replay *exactly the same* requests twice. Simulation gives identical input to every scheduler, which is the only way to compare them fairly on a recorded week. |
| A hard-disk model | The traces were recorded on disks. On a disk the order of requests changes the service time, so scheduling matters. An SSD model exists in the code but is not used for the results. |
| CritiQ drives mq-deadline | A go/no-go test early in the work showed plain mq-deadline far ahead of the others in this simulator (Step 9: the others are about 100% slower). Priorities on top of a weaker scheduler could never beat it. |
| Priority classes added to the simulated mq-deadline | Real Linux has them. With them, the baseline and CritiQ differ only in priorities. |
| The failed calibration is shown | Hiding it would be dishonest. It changes how the results must be read. |

### What the failed calibration means

The real servers used RAID arrays with caches and battery-backed write buffers. A model of
plain disks cannot reproduce their response times. The consequence is printed in amber:

> every result below is a comparison between schedulers on the same simulated device, not
> real-world milliseconds.

The results say "on this simulated device, scheduler A is faster than scheduler B". They do
not say "on a real server the P99 would be 23 ms".

### What to say

"The recorded requests are replayed on a model of a disk: seek plus rotation plus transfer.
We compare four schedulers. Our system sits on top of mq-deadline and only changes
priorities; with everyone at the default priority it is exactly plain mq-deadline, so the
comparison is like for like. We also checked the disk model against the recorded response
times, and that check failed. So our numbers are relative comparisons, not real milliseconds."

### Questions the panel may ask

**If the simulator does not match reality, are the results worth anything?**
They answer a narrower question, and they answer it properly: given the same requests and the
same device, does changing the priorities help? Both arms run on the same model, so its
errors affect both. What cannot be claimed is the absolute size of the gain on real hardware.

**Why are noop, kyber and bfq so much worse here?**
Because on a hard disk the main cost is head movement, and only mq-deadline sorts requests by
position. Our versions are approximations (no request merging, simplified BFQ). On an SSD the
ranking would be different.

**P1 and P2 are both "best-effort". Why have four priorities?**
In this simulation P1 and P2 behave the same, because mq-deadline has only three classes.
Four levels come from the original design, which targeted a scheduler with finer weights.
The honest summary: there are three effective levels here.

**Could a request in the idle class wait forever?**
No. Two protections: mq-deadline serves any request that has waited 10 seconds, and the
Feedback tier promotes a workload whose request waits more than 500 ms (Step 8).

---

## Step 4 — Tier 1, Observer

From here to Step 8 the screens follow **one real cycle**. The two grey lines under the
header say which one:

```
 live window: mix_b, 10 min from hour 146.0 of the week (test period, among its busiest 10%), 244,698 requests
 cycle shown: 1110 of 1,193 (555.5 s into the window)
```

So: device `mix_b`, a 10-minute window starting 146 hours into the week (the test period
begins at hour 142.8), containing 244,698 requests. Of its 1,193 cycles, cycle 1110 is shown.
The demo picks the most instructive cycle automatically: full mode, a latency-critical
workload present, several classes, and a priority change.

### What is on the screen

1. **RAW INPUT:** the requests of the last second.
2. **OUTPUT (a):** 12 features per active workload.
3. **The rule label** each workload would get.
4. **OUTPUT (b):** the tokens of one workload's last 32 requests.
5. **OUTPUT (c):** 60 statistics of the whole disk.

### RAW INPUT

```
 RAW INPUT: the 823 requests of the last 1 s (first 10 shown; table shape [823, 5])
time (us)     workload   op         offset (bytes)   size (bytes)
554,508,759   prn_0      read    1,132,204,890,626         32,768
554,512,164   prxy_0     write   1,189,888,313,859          1,024
554,513,757   proj_1     read       25,198,460,416         65,536
   requests per workload in the window: proj_1 528,  prn_0 223,  prxy_0 72   ->  3 active (>= 8 requests)
```

This is all the system ever sees: time, workload, read or write, offset, size. In this second
823 requests arrived: 528 from `proj_1`, 223 from `prn_0`, 72 from `prxy_0`. The fourth
workload of this device, `proj_4`, was silent, so it is not "active" and gets no decision in
this cycle. A workload needs at least 8 requests in the second to be measured.

### OUTPUT (a): the 12 features

```
workload   read%   log2 sz   size cv    seq   gap us   gap cv   req/s    MB/s   small wr   spread   queue   t.o.d
prxy_0         0      11.9      1.16   0.25   13,864     1.43      72    0.27       1.00    0.016       0    0.80
prn_0         71      14.7      0.85   0.12    4,223     2.10     223    5.97       0.09    0.013       0    0.80
proj_1       100      16.0      0.11   0.25    1,836     3.51     528   34.05       0.00    0.019       0    0.80
```

| Column | Feature | Meaning | In this cycle |
|---|---|---|---|
| read% | read_ratio | Share of requests that are reads | `prxy_0` 0% (all writes), `proj_1` 100% |
| log2 sz | mean_size_log2 | log2 of the mean request size in bytes. 12 = 4 KB, 14 = 16 KB, 16 = 64 KB | `proj_1` 16.0 = 64 KB requests; `prxy_0` 11.9 = about 4 KB |
| size cv | size_cv | How much sizes vary: standard deviation / mean. 0 = all the same size | `proj_1` 0.11: almost all the same size |
| seq | seq_score | Share of the last 8 requests that start where the previous one ended | low everywhere: mostly random access |
| gap us | gap_mean_us | Mean time between two requests, in microseconds | `proj_1` 1,836 us: one request every 2 ms |
| gap cv | gap_cv | How bursty the arrivals are. About 1 = random; above 1 = in bursts | `proj_1` 3.51: very bursty |
| req/s | iops | Requests per second | 72, 223, 528 |
| MB/s | mbps | Data per second | `proj_1` 34 MB/s |
| small wr | small_write_share | Share of requests that are writes of at most 16 KB | `prxy_0` 1.00: only small writes |
| spread | offset_spread | How much of the device the requests cover | small everywhere |
| queue | queue_depth | The workload's requests still waiting at the end of the cycle | 0 |
| t.o.d | time_of_day | Fraction of the day, 0 to 1 | 0.80 |

Reading the three rows in words: `prxy_0` is a trickle of small writes (a logger). `prn_0`
issues mostly reads at 223 per second in bursts. `proj_1` is a heavy stream of 64 KB reads.

### The rule label

```
workload   rule that fired   label
prxy_0     no rule matched   no label
prn_0      interactive       interactive
proj_1     no rule matched   no label
```

The traces do not say which application issued a request, so there is no ground truth for the
class. Labels for training are produced by five threshold rules over the 12 features:

| Class | Rule (checked in this order, first match wins) |
|---|---|
| system | at most 20 requests/s and at least 60% small writes |
| latency-critical | at least 70% reads, mean size at most 16 KB, at most 30% sequential, at least 50 requests/s |
| throughput | at least 60% sequential, mean size at least 64 KB, at least 5 MB/s |
| maintenance | at most 30% reads, mean size at least 32 KB, at most 50 requests/s |
| interactive | at least 50% reads, mean size at most 32 KB, bursty (gap cv at least 1) |

Check `prn_0` against them: 71% reads, mean size 2^14.7 (about 26 KB), gap cv 2.10. It fails
latency-critical because 26 KB is above 16 KB, and matches interactive. `prxy_0` fails the
system rule only because 72 requests/s is above 20. `proj_1` matches nothing.

Two of three workloads get **no label**. That is normal: 40 to 70% of windows match no rule.
Those windows are simply not used for training. At run time the classifier must still choose
a class for them, and Step 5 shows what it chooses.

### OUTPUT (b): the tokens

```
 OUTPUT (b)  tokens: int8 [3, 32, 4]   the last 32 requests of prn_0: raw values -> token ids [op, size, jump, gap]
#    op      size KB   jump MB    gap ms   tokens
1    read    4.0       -0.9       0.00     [0,3,9,1]
9    read    4.0       +2.0       15.60    [0,3,4,4]
10   read    4.0       seq        0.02     [0,3,1,1]
12   write   4.0       -3,146.3   0.02     [1,3,12,1]
```

`[3, 32, 4]` = 3 workloads, 32 requests each, 4 numbers per request. Each request becomes
four small integers, called tokens:

| Token | Number of values | How it is made | Reading `[0,3,9,1]` |
|---|---|---|---|
| op | 2 | 0 = read, 1 = write | 0: a read |
| size | 12 | Size bucket by powers of two: 0 = 512 bytes, 3 = 4 KB, 7 = 64 KB, 11 = 1 MB or more | 3: 4 KB |
| jump | 14 | Distance from where this workload's previous request ended. 0 = first request, 1 = sequential, 2 to 7 = forward by at most 64 KB, 1 MB, 16 MB, 256 MB, 4 GB, more; 8 to 13 = the same, backward | 9: backward, at most 1 MB (here 0.9 MB) |
| gap | 8 | Time since this workload's previous request. 1 = under 0.1 ms, 2 = under 1 ms, 3 = under 10 ms, 4 = under 100 ms, then 1 s, 10 s, more | 1: under 0.1 ms |

More rows decoded: row 10, `[0,3,1,1]`, is a sequential read. Row 12, `[1,3,12,1]`, is a
write that jumps 3,146 MB backward (jump 12 = backward, at most 4 GB). Row 9, `[0,3,4,4]`,
jumps forward 2 MB after a pause of 15.6 ms.

The last line of the block matters:

```
   padding rows: 0 - vocabulary [op, size, jump, gap] = [2, 12, 14, 8] - identical to what the pipeline fed the model: OK
```

It confirms that the table was rebuilt from the raw requests and is exactly what the model
received. If a workload has fewer than 32 requests in the second, the sequence is padded on
the left, and "padding rows" says how many.

### OUTPUT (c): the 60 system statistics

```
statistic        last 16   last 64   last 256               statistic   last 16   last 64   last 256
size_hist_0        0.062     0.172      0.320   |   log1p_gap_mean_us     7.397     7.132      7.138
size_hist_4        0.938     0.828      0.672   |                iops   573.230   778.106    789.743
read_share         0.938     0.938      0.945   |         class_mix_2     0.938     0.828      0.684
```

These describe the **whole disk**, regardless of workload: 20 statistics, each computed over
the last 16, the last 64 and the last 256 requests. 20 x 3 = 60.

| Statistic | Meaning |
|---|---|
| size_hist_0 to 7 | Share of recent requests in each of 8 size ranges: 0 = up to 4 KB, 4 = 32 to 64 KB, 7 = above 256 KB |
| read_share | Share of reads |
| seq_score_mean | Share of sequential requests |
| log1p_gap_mean_us, gap_cv | Mean time between requests (on a log scale) and how bursty they are |
| iops, log1p_mbps | Requests per second and MB per second |
| queue_depth_mean | Average queue length the recent requests found on arrival |
| class_mix_0 to 4 | Share of recent requests whose workload held each class, as decided by Tier 2 in earlier cycles |

Reading this cycle: `size_hist_4` is 0.94 over the last 16 requests, so the disk is dominated
by 32 to 64 KB requests (those of `proj_1`). `class_mix_2` (throughput) is 0.94 for the same
reason. Reads are 94%.

Why three windows: the last 16 requests show what is happening right now, the last 256 show
the recent trend. Comparing them reveals whether the load is changing.

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| No model in this tier | Measurement must be exact and cheap. It is plain counting over a sliding window. |
| A 1-second window, refreshed every 500 ms | Half a second holds too few requests for stable statistics; one second overlapping by half is smoother. |
| Tokens *and* features | The tokens feed the Transformer. The 12 features are used to make training labels, for the Random Forest baseline, and as the Guard's signals. The Transformer never sees the features. |
| Bucketed, logarithmic tokens | Sizes run from 512 bytes to megabytes and gaps from microseconds to seconds. Power-of-two buckets cover that range with a vocabulary of only 2 + 12 + 14 + 8 values, which a tiny model can learn. |
| Jump and gap relative to the same workload's previous request | What characterises a workload is its own pattern (sequential or random, steady or bursty), not where other workloads happen to be. |
| 32 requests per sequence | Enough to show a pattern, short enough for inference in milliseconds. |
| Rules for labels | With no application names in the trace, some definition of the classes is needed. Rules are transparent: anyone can check why a window got its label. |

### What to say

"This is the raw input of one half-second cycle: 823 requests from three workloads. The
Observer only counts. For each workload it produces twelve statistics and turns its last 32
requests into tokens, four small numbers each: read or write, size bucket, how far it jumped,
how long since the previous one. For the whole disk it produces sixty statistics. No model is
involved yet."

### Questions the panel may ask

**Why turn requests into tokens?**
A Transformer works on sequences of symbols from a small vocabulary, as a language model
works on words. A request has continuous values across many orders of magnitude; bucketing
makes each request four "words".

**Your labels come from rules you wrote. Is that not circular?**
The rules define the classes; that is stated as a limitation. What is *not* circular is the
classifier: it never sees the 12 features the rules use, only raw request tokens. So its
accuracy measures whether request sequences alone reveal the class. And the final judgement
of the system is latency, not label accuracy.

**Who chose the thresholds, such as 16 KB or 50 requests per second?**
They are design values written in the config, based on what the class names mean (a
latency-critical workload is many small random reads). They were not tuned on the test data.

**Why is the per-workload queue 0 while the system queue is about 7?**
They measure different things. `queue` is how many of that workload's requests are still
waiting at the instant the cycle ends. `queue_depth_mean` is the average queue length that
the last requests found when they arrived. A burst can find a queue of 7 and still be
finished by the end of the cycle.

**What happens to a workload with fewer than 8 requests?**
It is not measured in that cycle and keeps the priority it already has.

---

## Step 5 — Tier 2, Classifier (Trace Transformer)

### What is on the screen

1. **The model**, read from the loaded object.
2. **Step 1, generative:** the model predicting the next request, against what really came.
3. **Next-request accuracy** on validation data.
4. **Step 2, classification:** probability bars for each workload of this cycle.
5. **Quality on the test period**, per-class table and confusion matrix.
6. **Two amber notes.**

### The model

```
type                   TraceTransformer (causal Transformer encoder)
layers x heads         2 x 4
width / feed-forward   64 / 128
input                  32 requests x 4 tokens, vocabulary [2, 12, 14, 8] (+1 pad id each)
output heads           4 next-request heads + 1 class head (5 classes)
parameters             74,345
weights                CipherSmit/critiq-v2-models @ a321cf00466b
```

| Row | Meaning |
|---|---|
| causal Transformer | The same family as GPT. "Causal" means each position may look only at earlier requests, never later ones. |
| 2 x 4 | Two layers, four attention heads each |
| 64 / 128 | Each request is represented by 64 numbers; the inner layer has 128 |
| input | The tokens from Step 4. The four tokens of a request are each looked up in a table (an embedding) and the four results are added. |
| output heads | Four small outputs predict the *next* request's four tokens. One output on the last position predicts the *class*. |
| parameters | 74,345 learned numbers. For comparison, a small language model has millions to billions. |
| weights | Where the trained model is stored (Hugging Face) and which exact version is loaded |

The parameter count is computed from the loaded model on the spot, not written in the demo.

### Step 1, generative: predicting the next request

```
position   op predicted   size predicted   jump predicted                     gap predicted
28         read OK        4 KB+ OK         fwd <=64 KB OK                     <0.1 ms OK
29         read OK        4 KB+ OK         fwd <=64 KB X (was back <=64 KB)   <0.1 ms OK
32         read OK        4 KB+ OK         fwd <=64 KB X (was fwd <=1 MB)     <0.1 ms X (was <100 ms)
```

The model was first trained with no labels at all: given the requests so far, predict the
next one. This is the same self-supervised task that language models use ("predict the next
word"), and it is the generative-AI element of the project.

Each row is one position of `prn_0`'s real sequence. The model sees the requests before it
and predicts the next; the table marks each of the four predictions right or wrong and shows
what really came. Here it gets "read" and "4 KB" right every time and the timing mostly
right; the jump direction is hard, because this workload jumps around almost randomly.

```
token field   next-request accuracy (model)   always guessing the most common value
op                                    98.2%                                   45.2%
size                                  83.2%                                   43.2%
jump                                  54.1%                                   29.9%
gap                                   69.2%                                   45.0%
```

The right column is the simplest possible opponent: always answer the most frequent value.
The model beats it clearly on every field. The loss figure says the same: 2.78 against 5.94
(lower is better). So the model has learned the structure of request streams.

### Step 2, classification

```
   prn_0
     latency-critical  #####################################     91.9%
     interactive       ###                                        8.1%
     -> predicted latency-critical, confidence 92%, margin 84%   ->  stable class latency-critical (switched)
   proj_1
     latency-critical  ###                                        7.5%
     interactive       ##########                                25.4%
     throughput        ##########################                65.3%
     -> predicted throughput, confidence 65%, margin 40%   ->  stable class throughput (kept: same as before)
```

After pre-training, the model is fine-tuned on the rule labels to output five probabilities
per workload. They add up to 100%.

| Term | Meaning |
|---|---|
| predicted | The class with the highest probability |
| confidence | That probability |
| margin | The gap to the second-highest. A small margin means the model is torn between two classes. |
| stable class | The class the rest of the system uses |

**The stabiliser.** A raw prediction can flip from one cycle to the next. A flip changes the
priority, and changing priorities too often disturbs the scheduler. So the class changes only
when the new class wins 2 cycles in a row, or at once if its confidence is above 0.8. In this
cycle `prn_0` switches immediately, because 92% is above 80%.

Reading the three workloads: `prxy_0` is "system" with 99.9% (small writes, low rate).
`proj_1` is "throughput" with 65% (large reads). `prn_0` is "latency-critical" with 92%.

**Compare with the rule in Step 4.** The rule called `prn_0` "interactive", because its mean
size over the whole second (26 KB) is above the 16 KB limit. The Transformer sees its last 32
requests, which are 4 KB random reads arriving fast, and calls it latency-critical. This is
the model's main kind of disagreement with the rules, and the confusion matrix below shows it.

### Quality on the test period

```
macro-F1 (1.0 = perfect)                                               0.927 OK (target >= 0.85)
latency-critical recall                                     0.892 ! narrow miss (target >= 0.9)
macro-F1 on the held-out device                                                           0.925
linear probe on the frozen pre-trained model (validation)                                 0.779
```

Measured on 43,023 labelled windows of the test period, never used in training.

| Measure | Meaning | Value |
|---|---|---|
| precision (of a class) | Of the windows the model called this class, the share that really are | per class, below |
| recall (of a class) | Of the windows that really are this class, the share the model found | per class, below |
| F1 | One number combining precision and recall | per class, below |
| macro-F1 | The average F1 over the five classes, each counting equally, so a rare class matters as much as a common one | 0.927, target 0.85: met |
| latency-critical recall | Of the truly latency-critical windows, the share found. The most important one, because a missed urgent workload gets no priority. | 0.892, target 0.90: **narrowly missed** |
| macro-F1 on the held-out device | The same on `mix_c` | 0.925: no drop on the unseen mix |
| linear probe | The pre-trained model frozen, with only one linear layer trained on top | 0.779 |

The confusion matrix:

```
true \ predicted   latency-critical   interactive   throughput   maintenance   system
latency-critical              5,271           629            2             5        0
interactive                   1,249         9,239           22            31       60
throughput                        0             2          424             0        0
maintenance                       0             2            1         1,153        9
system                            0           116            0           139   24,669
```

Rows are the true class, columns the predicted class. The diagonal is correct. Read the first
row: of 5,907 truly latency-critical windows, 5,271 were found (that is the 0.892), and 629
were called interactive. Read the second row: 1,249 interactive windows were called
latency-critical.

So almost all errors are between **latency-critical and interactive**, the two neighbouring
read-heavy classes, which differ only by thresholds on size and rate. These are also the two
classes with the highest priorities (P0 and P1), so this confusion is the least harmful kind.
Background work is almost never mistaken for urgent work: no maintenance or system window was
called latency-critical.

### The two amber notes

> pre-training does not raise final accuracy: validation macro-F1 0.903 with it, 0.908 without.

The generative step works (the accuracy table above, and a linear probe reaching 0.78 shows
the pre-trained model already separates the classes fairly well). But after fine-tuning, a
model trained from scratch is just as accurate. This is reported, not hidden.

> the Random Forest baseline scores 0.9997, but only because the labels are rules over the very
> features it reads; it re-learns the rules.

A Random Forest on the 12 features looks almost perfect. That is not a real achievement: the
labels were computed from those same 12 features by simple thresholds, and a forest of
decision trees learns thresholds exactly. The Transformer never sees those features. And
when each classifier is put into the full system, the Transformer gives the better latency
result (Step 9).

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| A Transformer over raw request sequences | We wanted a model different from the inspiration paper's Random Forest, with a generative-AI element. More importantly, it learns from the raw sequence, not from the features the labels are defined on. |
| Generative pre-training, then fine-tuning | Pre-training needs no labels, and most of our windows have none (Step 4). It is the standard way to use unlabelled data. |
| Tiny (74,345 parameters) | It must answer for every workload every 500 ms on a CPU. Inference for all three models takes 8.7 ms per cycle. |
| Causal attention | Required for next-request prediction: a model that could see the next request would have nothing to predict. |
| A stabiliser after the model | Prevents priorities from flipping every cycle. |
| Why not an LSTM or a CNN | They would also work on sequences. The Transformer was chosen because the next-token objective is its natural training method and it fits the generative-AI theme. No claim is made that it beats an LSTM; that comparison was not run. |

### What to say

"The classifier is a small GPT-style Transformer, 74 thousand parameters. It was first
trained to predict the next request, with no labels; here it is doing that on this workload's
real sequence. Then it was fine-tuned to output the class. For this cycle it says: system,
latency-critical, throughput. On unseen test data its macro-F1 is 0.927, above our target;
the recall for the latency-critical class is 0.892, just under our 0.90 target. We also
report that pre-training did not improve the final accuracy."

### Questions the panel may ask

**Where exactly is the generative AI?**
The Transformer is trained generatively: it models the distribution of the next request given
the previous ones, like a language model. The beta-VAE in the next step is also a generative
model. No text or image is generated; what is generated is a prediction of the next disk
request.

**If pre-training does not help accuracy, why keep it?**
Three reasons, given honestly. It is how the unlabelled majority of windows gets used. The
frozen pre-trained model alone reaches 0.78, which shows it learned useful structure. And the
result "it does not help here" is itself a finding. With only five classes and 64,000
labelled examples, the labelled data is already enough.

**The Random Forest has 99.97%. Why not use it?**
Its score only shows it copies the rules. Put into the full system it is worse: mean change
+4.0% instead of −10.5%, with one window 419% slower (Step 9). The forest's hard thresholds
make its class flip when a feature crosses a boundary; the Transformer's output is smoother.

**The rule says `prn_0` is interactive and the model says latency-critical. Who is right?**
There is no ground truth; the classes are defined by the rules. On this window the model
disagrees with the rule. It is the one confusion the model makes regularly, between two
neighbouring classes that both get high priority.

**Why macro-F1 and not accuracy?**
The classes are unbalanced: 24,924 system windows against 426 throughput windows. Plain
accuracy would be high even if the rare classes were all wrong. Macro-F1 counts each class
equally.

**How was it trained?**
238,737 sequences were sampled from the devices (at most 2,000 per workload per day). The
117,170 from the training period were used for pre-training, for 4 epochs. Fine-tuning used
the 64,189 of them that have a label, with early stopping on validation macro-F1 and with
class weights so rare classes are not ignored.

---

## Step 6 — Tier 3, Fingerprinter (beta-VAE)

### What is on the screen

1. **INPUT:** the 60 system statistics from Step 4.
2. **OUTPUT:** the 32-number fingerprint.
3. **The familiarity check.**
4. **A scatter chart** of 3,000 saved fingerprints with this cycle marked.
5. **The quality table**, with two missed targets.

### The fingerprint

```
 OUTPUT  fingerprint (mean of the latent): float64 [32]
    -0.020   -0.041   -0.010   -0.097   -0.039   +0.047   -0.006   +0.080
    -0.093   -0.000   +0.022   -2.353   -0.002   -0.007   +0.030   -0.049
    -0.018   -0.006   +0.010   -0.046   +0.021   -0.021   +0.015   +0.479
    ...
```

A **variational autoencoder (VAE)** has two halves. The encoder squeezes the 60 statistics
into 32 numbers. The decoder tries to rebuild the 60 from those 32. To rebuild well, the 32
numbers must hold the essence of the input. Those 32 numbers are the fingerprint: a compact
description of "what the disk is doing right now".

Look at the values: most are close to 0, a few are large (−2.353, +0.479). Only the large
ones carry information. That is what "7 of 32 units active" in the quality table means.

### The familiarity check

```
reconstruction error                    0.14 OK below the alarm level 4.70
distance to the nearest known pattern   3.68 OK below the alarm level 6.41
nearest known pattern                                             #2 of 8
out-of-distribution flag                                       familiar OK
state                                                               ready
```

| Row | Meaning |
|---|---|
| reconstruction error | How badly the decoder rebuilt the 60 numbers. The model can only rebuild what resembles its training data, so a high error means "I have not seen anything like this". |
| distance to the nearest known pattern | After training, the fingerprints were grouped into 8 typical load patterns (k-means clustering). This is how far the current fingerprint is from the nearest one (Mahalanobis distance, which accounts for each group's shape). |
| alarm level | The 99th percentile of that value on validation data. Only 1% of normal cycles exceed it. |
| out-of-distribution (OOD) flag | Raised if either value is above its alarm level |
| state | "ready" once 256 requests have been seen; before that the largest statistics window is not full |

In this cycle both values are far below their alarm levels: the situation is familiar, and
the models may be trusted.

### The scatter chart

Each dot is the fingerprint of one saved cycle, projected from 32 dimensions to 2 so it can
be drawn (PCA; the title says the 2 dimensions keep 97% of the variation). Each colour is one
of the 8 known load patterns. The marker "this cycle" shows where the current cycle falls: in
the middle of a group, which is the picture of "familiar".

### The quality table

```
cluster separation (silhouette)                                      0.645 OK   >= 0.3
active latent units                                         7 of 32 ! missed    >= 16
next-cycle P99 prediction (R2)                      0.011 ! missed: not used   >= 0.5
flagged unfamiliar: test period / held-out device                0.8% / 0.7%        -
```

| Row | Meaning | Verdict |
|---|---|---|
| silhouette | How well separated the 8 patterns are; from −1 to 1, higher is better | 0.645, target met |
| active latent units | How many of the 32 numbers actually carry information | 7, target 16: **missed** |
| next-cycle P99 prediction | The model also tried to predict the next cycle's P99 latency. R2 = 1 is perfect, 0 is no better than guessing the average | 0.011: **missed**, so this prediction is not used |
| flagged unfamiliar | Share of cycles raising the OOD flag | 0.8% on test, 0.7% on the held-out device |

The last row is good news: the alarm level was set to flag 1% on validation data, and on new
data it flags about the same share. The check is calibrated, and the unseen device does not
look strange to it.

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| A second model for the whole disk | The classifier sees one workload at a time. Whether the *combination* on the disk is normal needs a view of everything. |
| An autoencoder for "have I seen this?" | Anomaly detection by reconstruction is a standard technique: train only on normal data, and what cannot be rebuilt is abnormal. No labels are needed. |
| Beta-VAE rather than a plain autoencoder | The VAE's extra term keeps the fingerprints in an orderly space, which makes distances between them meaningful. This was tested: with a plain autoencoder the system does clearly worse (median −0.5% instead of −4.7%, Step 9). |
| 8 clusters | A design value. The silhouette of 0.645 shows the groups are well separated. |
| Alarm at the 99th percentile | Flags the rarest 1% of situations: rare enough not to switch the models off constantly. |

### What the two missed targets mean

- **7 active units instead of 16.** The 60 statistics are strongly related to each other
  (three windows of the same 20 quantities), so 7 numbers are enough to describe them. The
  target was set too optimistically. The clustering and the alarm still work.
- **P99 prediction, R2 = 0.011.** The next cycle's tail latency cannot be predicted from the
  current statistics on this data. Tail latency in a 500 ms cycle is decided by a handful of
  requests in a burst that has not arrived yet. The prediction is therefore not used for any
  decision.

### What to say

"The second model looks at the whole disk. It compresses the sixty statistics into a
32-number fingerprint, and checks two things: can it rebuild the input, and is the
fingerprint close to one of eight load patterns it knows. Here both are fine, so the
situation is familiar. Two of our targets for this model were missed, and they are shown in
amber: only 7 of the 32 numbers are used, and its latency forecast does not work, so we do
not use that forecast."

### Questions the panel may ask

**What is the difference between an autoencoder and a VAE?**
An autoencoder maps each input to one point. A VAE maps it to a small cloud (a mean and a
spread) and is penalised if these clouds drift far from a standard shape. The result is a
smoother, more regular space. "Beta" is the weight of that penalty; here it rises from 0 to
0.5 during training.

**What is the fingerprint used for?**
Two things. The Guard uses the familiarity check (Step 7). The Policy receives the 32
numbers as context for its decision (Step 8).

**If the forecast failed, why is it on the screen?**
Because it was a stated target and it was missed. Hiding it would misrepresent the work.

**Why Mahalanobis distance and not ordinary distance?**
The groups are not round. Mahalanobis distance measures "how many standard deviations away,
in that group's own shape", so a stretched group is judged fairly.

---

## Step 7 — Tier 4, Guard

### What is on the screen

1. **INPUT of this cycle:** the signals the Guard reads.
2. **RULE TRACE:** the nine rules, with which one decided.
3. **OUTPUT:** the mode and the logged reason.
4. **A strip** showing the mode in every cycle of the window, and the share of each mode.

### The three modes

| Mode | Meaning | Trust in the models |
|---|---|---|
| FULL | Priorities come from the policy network | Full |
| CLASS_ONLY | Priorities come from the fixed class table only | Partial: the classifier is trusted, the policy is not |
| BYPASS | No priorities at all: plain mq-deadline | None |

### The input

```
signal                                            value                               from
requests seen so far                              224,086 (cold start below 256)      Tier 1
workloads on the device in the last cycles        3                                   Tier 1
class diversity (entropy over active workloads)   1.58 bits (homogeneous below 0.3)   Tier 2
mean classifier confidence                        86% (low below 60%)                 Tier 2
fingerprint state / OOD flag                      ready / familiar                    Tier 3
change-detector alarms (Page-Hinkley)             none                                Tier 1 signals
```

| Signal | Meaning |
|---|---|
| requests seen | Below 256 the system has just started and its statistics are not reliable |
| workloads on the device | If only one workload is present there is nobody to prioritise it against |
| class diversity | Entropy of the classes of the active workloads. 0 bits = all the same class; three different classes give 1.58 bits (log2 of 3), which is what is shown |
| mean confidence | Average of the classifier's confidence over the workloads |
| fingerprint state / OOD | From Step 6 |
| change-detector alarms | A statistical test (Page-Hinkley) on the request rate, the mean size and the read share. It raises an alarm when one of them shifts suddenly. |

### The rule trace

```
#   rule                                                                mode it sets          this cycle
1   no model available                                                  BYPASS                OK does not apply
2   cold start: fewer than 256 requests seen                            CLASS_ONLY            OK does not apply
3   change detected (sudden shift in rate, size or read share)          CLASS_ONLY            OK does not apply
4   all active workloads share one class for 5 cycles (alone: BYPASS)   CLASS_ONLY / BYPASS   OK does not apply
5   models unreachable, classifier still answers                        CLASS_ONLY            OK does not apply
6   fingerprint not ready (largest window not full)                     CLASS_ONLY            OK does not apply
7   unfamiliar situation (out-of-distribution)                          CLASS_ONLY / BYPASS   OK does not apply
8   no policy output                                                    CLASS_ONLY            OK does not apply
9   otherwise: everything looks normal                                  FULL                  -> THIS RULE DECIDES
 OUTPUT: mode FULL   logged reason: "in distribution"   (target mode FULL; hysteresis: target reached)
```

The rules are checked from top to bottom, and the first one that applies decides. They are
ordered from "most reason to distrust" to "nothing wrong". In this cycle none of the eight
warnings applies, so rule 9 gives FULL.

The reason is logged in every cycle, so afterwards one can always answer "why did the system
do that at that moment?".

Two extra safety mechanisms, named in the PROCESS lines:

- **Hysteresis.** Moving to a *more* trusting mode needs the same verdict 3 cycles in a row.
  Moving to a *safer* mode happens at once. The system is slow to trust and quick to back off.
- **P0 cap.** If more than 60% of the workloads would get P0, all of them are put back to P1.
  If everybody is urgent, nobody is.

### The mode strip

```
 Guard mode over the whole window (1,193 cycles, left = start, right = end):
   CCCCCBBBFFFFFFFFFFCFCCFFFFFFFFCFCFFCFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFCFCFFFFFFFFFCCFFFFFFFFFCFFCFFCC...
   F FULL 76%    C CLASS_ONLY 22%    B BYPASS 3%
```

One character (one coloured block in normal mode) per group of cycles, from the start of the
window on the left to its end on the right. The window starts in CLASS_ONLY (cold start),
passes through BYPASS, and then is mostly FULL with short returns to CLASS_ONLY. In this
window the models were fully trusted in 76% of the cycles.

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| A Guard at all | A learned model can be confidently wrong on input unlike its training data. In a scheduler a wrong decision delays real work. The Guard makes the worst case "plain mq-deadline", which is the system everyone already accepts. |
| Rules, not another model | The safety layer must be predictable and checkable by reading it. A learned guard could fail in exactly the unfamiliar situations it is meant to catch. |
| Three modes, not on/off | When the policy cannot be trusted, the classifier often still can. CLASS_ONLY keeps most of the benefit. |
| Diversity counted by workloads, not by I/O volume | An earlier version weighted by volume. One heavy workload then made the mix look "all one class", and the Guard switched CritiQ off in 42% of the busiest cycles, exactly when a small urgent workload was competing with a heavy one. Found and fixed using the validation period. |
| Bypass when only one workload is present | With a single workload, priorities could only reorder its own requests against each other. A safety test showed this made a lone workload 11.8% slower; the rule fixed it. |

### What the Guard is worth

Step 9 measures it. With the Guard switched off, the median result is the same, but one of
the 50 windows becomes 97% slower than plain mq-deadline. With the Guard, the worst window is
3.5% slower. The Guard does not make the system faster. It removes the disaster.

### What to say

"The Guard decides how far to trust the models in this cycle. It is nine plain rules, checked
in order. Here none of the warning signs applies, so it allows full mode. If the situation
were unfamiliar, or the system had just started, or the workload had suddenly changed, it
would fall back to the fixed table or to plain mq-deadline. Over this whole window it allowed
full mode in 76% of the cycles."

### Questions the panel may ask

**What is the worst that can happen with the Guard in place?**
BYPASS: every workload at the default priority, which is exactly plain mq-deadline. The
robustness tests in Step 9 check that the system is never more than 2% worse than that.

**How does the change detector work?**
The Page-Hinkley test keeps a running average of a signal and accumulates how far new values
drift from it. When the accumulated drift passes a threshold, it raises an alarm. On an alarm
the Guard uses CLASS_ONLY for 2 cycles and the Observer's windows are reset, because
statistics gathered before the change no longer describe the workload.

**Why is the threshold 256 requests, 3 cycles, 60%?**
Design values in the config. 256 is the size of the largest statistics window, so before
that the fingerprint is incomplete. The others are conservative choices; the ones that were
changed during the work were changed on the validation period.

**Does the Guard ever reduce the benefit?**
Yes, slightly: every cycle not in FULL mode gives up what the policy might have added. That
is the price of safety, and the ablation shows the price is small.

---

## Step 8 — Tiers 5 to 7, Policy, Actuator, Feedback

### What is on the screen

1. **TIER 5 INPUT:** the 38 numbers per workload.
2. **TIER 5 OUTPUT:** the priority table.
3. **TIER 6 ACTUATOR:** the priority changes actually sent.
4. **TIER 7 FEEDBACK:** the latencies of the requests that finished.
5. **How the policy's training labels were made.**
6. **What the seven tiers cost** in time.

### Tier 5 input

```
 TIER 5 INPUT   policy_input: float32 [3, 38]   = fingerprint [32] | class one-hot [5] | confidence [1]
   prxy_0   [-0.02, -0.04, -0.01, -0.10, ... | 0 0 0 0 1 | 1.00]
   prn_0    [-0.02, -0.04, -0.01, -0.10, ... | 1 0 0 0 0 | 0.92]
   proj_1   [-0.02, -0.04, -0.01, -0.10, ... | 0 0 1 0 0 | 0.65]
```

Per workload, 38 numbers in three parts:

- **The fingerprint, 32 numbers.** The same for all three rows, because it describes the
  whole disk.
- **The class as five 0/1 values.** `1 0 0 0 0` = latency-critical, `0 0 1 0 0` =
  throughput, `0 0 0 0 1` = system. This form (one-hot) is how a category is given to a
  neural network.
- **The confidence, 1 number.** From Step 5.

So the policy is told: "the disk as a whole looks like this; this workload is of this class;
the classifier is this sure".

### Tier 5 output

```
 TIER 5 OUTPUT  (Guard mode this cycle: FULL)
workload   class              class-map priority   MLP priority    final priority   mq-deadline class
prxy_0     system             P3                   P3 (98% sure)   P3               idle
prn_0      latency-critical   P0                   P0 (79% sure)   P0               real-time
proj_1     throughput         P2                   P2 (98% sure)   P2               best-effort
```

| Column | Meaning |
|---|---|
| class | The stable class from Step 5 |
| class-map priority | What the fixed table says: latency-critical P0, interactive P1, throughput P2, maintenance P3, system P3 |
| MLP priority | What the policy network says, and its own probability for that answer |
| final priority | What is applied. FULL mode: the MLP's answer. CLASS_ONLY: the class map's. BYPASS: P2 for everyone. |
| mq-deadline class | What that priority means to the scheduler (Step 3) |

In this cycle the network and the fixed table agree on all three workloads. That is the usual
case, and it is an honest thing to point out: Step 9 shows that the network does not beat the
table.

### Tier 6, Actuator

```
 TIER 6 ACTUATOR: 1 priority change(s) sent to mq-deadline this cycle
   prn_0: P1 -> P0 (real-time)
   over the whole window: 335 changes in 1,193 cycles
```

This is the moment the system acts. `prn_0` was at P1; it was just re-classified as
latency-critical (Step 5), so it is promoted to P0 and its requests now go into
mq-deadline's real-time queue, ahead of the heavy 64 KB reads of `proj_1`.

Only *changes* are sent. Over the whole 10-minute window there were 335 changes in 1,193
cycles, about one every four cycles: the system is not thrashing.

In the simulation this sets the workload's priority inside the simulated scheduler. On a live
Linux system the same step would be a call to `ioprio_set` or a cgroup setting. That live
part is not implemented.

### Tier 7, Feedback

```
 TIER 7 FEEDBACK: 390 requests finished in this cycle
request class (evaluation tag)   P99 latency of this cycle's finished requests
interactive                                                            23.7 ms
throughput                                                             20.0 ms
system                                                                 32.9 ms
   workloads waiting too long (> 500 ms): 0 - starvation promotions over the whole window: 0
```

The Feedback tier records the latency of every finished request. This is the raw material of
all results in Step 9.

**Why the class names here differ from the table above.** These are *evaluation tags*. To
compare arms fairly, every request is given a class once, beforehand, from a replay at
default priorities, and that tag is the same in every arm. So "latency-critical P99" means
the same set of requests under plain mq-deadline and under CritiQ. The live classification of
this cycle (where `prn_0` has just switched to latency-critical) can differ from the tag
fixed beforehand (where its requests in this cycle are tagged interactive).

**Starvation promotion.** If any workload has a request waiting more than 500 ms, it is
promoted one priority level in the next cycle. In this window that was never needed: 0
promotions. Background work was slowed but never starved.

### How the policy's training labels were made

```
   snapshot the simulator -> give one workload P0, P1, P2, P3 in turn -> simulate 2 s ahead for each
   -> cost of each = weighted P99 slowdown per class + starvation penalty
   -> label = the class map's priority unless another lowers the cost by more than 0.02
labelled examples   all priorities cost the same (disk not contended)   label differs from the class map
           50,000                                               82.9%                               2.7%
   policy MLP on validation labels: accuracy 0.923, macro-F1 0.852  (trained on 38,783 examples)
```

To train a network to choose priorities, examples of "the right priority" are needed, and no
such data exists. They were produced by **counterfactual simulation**, that is, by trying:

1. Freeze the simulator at some cycle (a snapshot).
2. For one workload, try P0, then P1, then P2, then P3, each time simulating the next 2
   seconds from the same frozen state.
3. Score each attempt with a cost: the P99 slowdown of each class, weighted (latency-critical
   0.40, interactive 0.25, throughput 0.15, maintenance 0.10, system 0.10), plus a penalty
   for requests that wait more than 500 ms.
4. The label is the class map's priority, unless another priority is better by more than 0.02.

The three numbers under it are an honest description of those labels:

- **50,000** examples were made.
- In **82.9%** of them the disk was not busy, and every priority gave the same result. A
  priority only matters when requests queue.
- In only **2.7%** does the best priority differ from the fixed table.

That last number explains the main finding of Step 9 in advance: if the best answer equals
the table 97.3% of the time, a network trained on these labels has almost nothing to add to
the table.

### What the seven tiers cost

```
tier               mean ms   median ms   P99 ms
t1_observer           4.10        3.45    19.71
inference             8.72        5.78    50.96
...
total                14.46       10.90    60.41
   total 14.5 ms of 500 ms (about 3% of a cycle)
```

Time spent per cycle, measured over all the saved experiments. "inference" is the three
models together. The total is 14.5 ms on average, 3% of the 500 ms cycle, in Python on a
laptop CPU with no GPU. Even the slowest 1% of cycles (60 ms) fit easily.

### What we did and why

| Choice | Why this, and not something else |
|---|---|
| A small MLP (38 to 64 to 32 to 4) | The input is a short vector and the output is one of four values. Nothing larger is needed. |
| Supervised learning on what-if labels, not reinforcement learning | The inspiration paper uses a Deep Q-Network. Reinforcement learning needs a reward design and a very large number of trial runs, and is often unstable. Here the simulator can be frozen and each option tried directly, which gives the answer as a label. It is also a deliberate difference from the paper. |
| Background classes tolerate delay in the cost | A backup that takes three times as long harms nobody. Without this, the large relative slowdown of background work outweighed every gain for urgent work, and the cheapest policy was to never prioritise anything. In the first attempt 87% of labels said "idle". |
| The class map as the default label | When all priorities tie (83% of cases), some label must be chosen. With "do nothing" as the default the labels were unpredictable noise. |
| Only changed priorities are sent | Fewer calls into the scheduler. |
| Starvation promotion | A second protection for background work, on top of mq-deadline's own 10-second rule. |

### What to say

"The policy gets 38 numbers per workload: the fingerprint, the class and the confidence, and
outputs a priority. Here the print-server workload, just recognised as latency-critical, is
promoted from P1 to P0, the real-time class. That is the single action of this cycle. The
feedback tier then records the latency of every finished request. The policy was trained on
labels we made by freezing the simulator and trying each priority. The whole loop costs 14.5
milliseconds of each 500."

### Questions the panel may ask

**Why not reinforcement learning, as in the paper?**
See the table above: trying each option in a frozen simulator gives a direct label, which is
simpler and more stable than learning from rewards. We also chose on purpose not to repeat
the paper's models.

**The network agrees with the fixed table almost always. What is it for?**
On this data it adds no speed, and we say so. The labels themselves differ from the table in
only 2.7% of cases. What the learned path adds, together with the Guard and the fingerprint,
is context-awareness and a safety layer; Step 9 shows the worst case is smaller with it.

**Who chose the cost weights (0.40, 0.25, ...)?**
They are assumptions, marked as such in the config: urgent classes weigh more. The tolerance
of 3x for background work and the minimum gain of 0.02 are assumptions too. This is listed
under limitations.

**Is 2 seconds of look-ahead enough?**
It is 4 cycles. Longer horizons cost proportionally more simulation for 50,000 examples x 5
trials. It is a limitation that effects beyond 2 seconds are not seen.

**How would this run on real Linux?**
Tier 6 would call `ioprio_set` for the processes of a workload, or set a cgroup I/O class.
The observation side would read the block layer's request events. This is designed but not
implemented.

---

## Step 9 — Results

This is the most important screen. Take your time on it.

### What is on the screen

1. **The HEADLINE panel.**
2. **A bar chart:** one bar per window.
3. **A latency curve (CDF)** for one window, and a small table for that window.
4. **Who gains and who pays:** a table and a chart per request class.
5. **The other Linux schedulers.**
6. **Typical load.**
7. **Ablations**, with three takeaways.
8. **Robustness tests.**
9. **Targets that were not met.**

### How the comparison is made (the INPUT / PROCESS lines)

- 50 windows: the 5 devices x 10 windows each. Each is 10 minutes from the **test period**,
  taken from the busiest 10% of that device's 10-minute windows.
- Every window is replayed under every arm: the same requests, the same simulated device.
- For each window: change = P99 under the arm / P99 under plain mq-deadline − 1. **Negative
  means faster.** Each window is its own control, so a busy window is compared only with
  itself.

### The headline

```
+----------------------------------------------- HEADLINE ------------------------------------------------+
|  P99 latency of latency-critical requests, against plain mq-deadline (busy windows of the test period)  |
|                                                                                                         |
|  mq-deadline + CritiQ                                                                                   |
|     median change -4.7%    mean -10.5%    faster in 43 / slower in 4 / unchanged in 3 of 50 windows     |
|     best window -42.9%    worst window +3.5%    Wilcoxon p = 2.6e-06  (not chance)                      |
|                                                                                                         |
|  mq-deadline + class map alone                                                                          |
|     median change -6.6%    mean -12.3%    faster in 47 / slower in 1 / unchanged in 2 of 50 windows     |
|     best window -52.3%    worst window +6.8%    Wilcoxon p = 2.9e-08  (not chance)                      |
+---------------------------------------------------------------------------------------------------------+
```

| Number | Meaning |
|---|---|
| median change −4.7% | Sort the 50 windows by their change; the middle one is 4.7% faster. Half the windows improved by more than this. |
| mean −10.5% | The average. It is larger than the median because a few windows improved a lot (up to 43%). |
| faster in 43, slower in 4, unchanged in 3 | The consistency of the effect. This is the strongest number. |
| best −42.9%, worst +3.5% | The range. The worst case is a small loss. |
| Wilcoxon p = 2.6e-06 | The probability of seeing such a one-sided pattern if CritiQ really made no difference: about 3 in a million. The usual threshold for "significant" is 0.05. |

**"mq-deadline + class map alone"** is a simpler variant: only the Observer and the
Classifier, plus the fixed class-to-priority table. No fingerprint, no Guard, no policy
network. It does slightly *better* at the median (−6.6%). The amber line says so:

> honest reading: the fixed class map alone (-6.6%) is at least as good at the median as the
> full system (-4.7%): the gain comes from recognising the class.

The grey line about "pooled over all windows" (382 ms against 410 ms) is the plain average of
P99 over all windows. It is dominated by a few overloaded windows with P99 in the thousands
of milliseconds, which is why the per-window comparison is the fairer measure.

### The per-window chart

One bar per window, sorted from best to worst. Bars going down (green) are windows where
urgent requests got faster; bars going up (red) are where they got slower. The picture to
point at: almost all bars go down, the few that go up are tiny.

### The latency curve

```
this window, latency-critical   requests   P50 ms   P95 ms   P99 ms   P99 vs mq-deadline
plain mq-deadline                  9,958      5.2     15.2     32.7                    -
class map alone                    9,958      5.2     11.9     22.5               -31.2%
CritiQ                             9,958      5.2     11.9     23.6               -28.0%
```

This is the window walked through in Steps 4 to 8, so the audience sees the outcome of the
cycle they just watched. The chart is a cumulative distribution (CDF) of the slowest 20% of
latency-critical requests: for each latency on the horizontal axis, the share of requests
that finished within it. A curve further to the **left** is faster.

Read the table: the typical request (P50) takes 5.2 ms under all three, so nothing changes
for the typical request. The slow tail does change: P95 falls from 15.2 to 11.9 ms and P99
from 32.7 to 23.6 ms. That is exactly what prioritisation should do: it does not make the
disk faster, it stops urgent requests from getting stuck behind others.

Note that this window improved by 28%, much more than the 4.7% median. It was picked for the
walkthrough because it is instructive, and the headline is the median over all 50. Say so if
asked.

### Who gains and who pays

```
request class       n   map median   map mean   faster/slower   CritiQ median   CritiQ mean   faster/slower
latency-critical   50        -6.6%     -12.3%            47/1           -4.7%        -10.5%            43/4
interactive        50        -3.0%      -4.1%           38/10           -3.0%         -3.5%            39/8
throughput         42        -0.0%      +0.9%           24/11           -0.0%         +2.1%           23/12
maintenance        43        +6.1%     +33.8%            5/30           +5.6%        +29.4%            6/29
system             50       +18.7%     +97.8%            4/46          +18.9%       +114.8%            4/45
all                50        +0.7%      +5.0%           16/34           +0.6%         +5.2%           15/35
```

The same measurement for each class of request. `n` is the number of windows containing that
class. The pattern is the whole story of the project in one table:

- **latency-critical and interactive get faster** (the classes given P0 and P1);
- **throughput is unchanged** (P2, the default);
- **maintenance and system get slower** (P3, the idle class): +5.6% and +18.9% at the median;
- **all requests together: +0.6%**, essentially unchanged.

A scheduler cannot create disk time. It can only decide who waits. CritiQ moves waiting time
from urgent work to background work. The amber note states the cost plainly.

The mean for the system class (+114.8%) is much larger than its median (+18.9%): in a few
windows background work was delayed badly. That is a real cost and is not hidden.

### The other schedulers

```
   noop               |#################################################### +102.7%
   kyber              |################################################################################## +160.3%
   bfq                |######################################################### +111.1%
   class map alone ###| -6.6%
   CritiQ           ##| -4.7%
                      0 = plain mq-deadline; left of it = faster, right = slower
```

The other three Linux schedulers, replayed on the same windows, are about twice as slow as
plain mq-deadline for urgent requests. This shows two things: mq-deadline is the right
baseline (it is the hardest one to beat here), and CritiQ's gain is on top of the best
existing scheduler, not over a weak one.

### Typical load

```
request class      arm               windows   median change   mean change   faster / slower   worst window
latency-critical   CritiQ                 47          -0.00%         -3.6%            24 / 2          +1.7%
```

The same comparison on 50 *randomly chosen* windows instead of the busiest ones. The median
change is zero. Most of the week the disk is not busy, no queue forms, and there is nothing
to reorder. This is why the headline uses busy windows, and it is also a safety result: when
there is nothing to gain, CritiQ does no harm (worst window +1.7%).

### The ablation table

An ablation removes or replaces one part of the system and measures what is lost. It shows
what each part is worth.

```
arm                  what is different                           median     mean   faster/slower     best     worst
critiq               full CritiQ (all seven tiers)                -4.7%   -10.5%            43/4   -42.9%     +3.5%
static_map           classifier + fixed class map only            -6.6%   -12.3%            47/1   -52.3%     +6.8%
no_guard             Guard off: the models are always trusted     -4.9%    -8.2%            42/5   -42.9%      +97%
no_vae               no fingerprint, no familiarity check         -4.9%    -8.6%            45/3   -42.9%      +97%
plain_ae             plain autoencoder instead of the beta-VAE    -0.5%    -3.7%           30/11   -53.0%      +22%
single_window        system stats from one window, not three      -4.8%   -10.0%            43/4   -52.3%      +38%
no_change_detector   change detector (Page-Hinkley) off           -5.0%   -10.7%            44/3   -42.9%     +2.2%
homogeneous_bypass   old rule: single-class device -> BYPASS      -4.1%    -8.7%            40/5   -42.9%     +2.2%
rf_classifier        Random Forest instead of the Transformer     -2.7%    +4.0%           37/10   -31.1%     +419%
```

The "worst" column is the one to look at. A red box marks a window made more than 20% slower.

| Row | What it tells us |
|---|---|
| `no_guard`, `no_vae` | The median barely moves (−4.9%), but the worst window goes from +3.5% to **+97%**. The Guard and the fingerprint are a safety layer: they do not improve the typical case, they prevent the disaster. |
| `plain_ae` | With a plain autoencoder the median falls to −0.5% and 11 windows get worse. The beta-VAE's regular fingerprint space matters. |
| `single_window` | Using one statistics window instead of three leaves the median unchanged but the worst case rises to +38%. |
| `no_change_detector` | No visible effect on these windows (slightly better, in fact). The change detector is not needed for this result; it is kept for sudden shifts, which these windows do not contain. |
| `homogeneous_bypass` | The Guard's earlier rule gives a smaller gain (−4.1%). The changed rule is better. |
| `rf_classifier` | With the Random Forest, the mean turns positive (+4.0%, slower on average) and one window is **419% slower**. The classifier that scored 99.97% on labels is the worst one in the real system. |
| `static_map` | The simplest variant is the best at the median. |

The three numbered takeaways under the table say the same in sentences. They are computed
from the table, not written by hand.

### Robustness

```
test                 situation                     result         detail
cold_start           start-up, models not ready     PASS 5/5      worst P99 ratio 1.000
unseen_hosts         device held out of training    PASS 10/10    worst P99 ratio 0.991
homogeneous          all workloads in one class     PASS 50/50    worst P99 ratio 1.000; mean BYPASS share 91%
complex_mix          many workloads on one device   PASS 10/10    worst P99 ratio 1.000
sudden_shift         workload changes abruptly      NOT RUN       not run / no segments
simulator_fidelity   simulated vs real latency      FAIL 0/8      median Pearson 0.061, Spearman 0.110 (target 0.85)
```

Stress tests of one rule: **CritiQ must never be more than 2% worse than plain mq-deadline.**
"P99 ratio" is CritiQ's P99 divided by plain mq-deadline's in the worst window; 1.000 means
identical, below 1 means CritiQ was faster.

| Test | Result |
|---|---|
| cold_start | The first 10 seconds of each device. Passed 5 of 5: never worse than the baseline, because the Guard holds back until enough has been seen. |
| unseen_hosts | The held-out device `mix_c`. Passed 10 of 10; even the worst window is slightly faster (0.991). |
| homogeneous | A device with no mix of classes: one workload replayed alone. Passed 50 of 50; the Guard bypasses in 91% of cycles, as it should. |
| complex_mix | All devices merged into one. Passed 10 of 10. |
| sudden_shift, all_critical, unseen_alibaba | **Not run.** No window of this dataset has the required situation, and the Alibaba traces were not available. They are shown as not run, not as passed. |
| simulator_fidelity | **Failed.** This is the calibration check of Step 3. |

### Targets that were not met

The last block lists every missed target in amber: the classifier's latency-critical recall
(0.892 against 0.90), the VAE's active units and forecast, the simulator calibration. Each
was explained in its own step.

### What to say

"This is the answer to our question. On 50 busy windows of unseen test data, the P99 latency
of urgent requests is lower than under plain mq-deadline in 43 windows, higher in 4, by 4.7%
at the median and up to 43% in the best window. The probability that this is chance is about
3 in a million. It is not free: background work becomes slower, by 19% at the median for the
system class. Two honest findings: a simple fixed table does about as well as our learned
policy, and what the Guard and the fingerprint add is safety: without them one window became
97% slower."

### Questions the panel may ask

**4.7% is small. Is the project a success?**
The effect is small at the median and very consistent: 43 of 50 windows, p of 3 in a
million. In the windows with real contention it is large (up to 43%; 28% in the window shown
in the demo). In many busy windows the urgent workload is simply not the one being delayed,
so there is little to fix. The honest claim is "a reliable, modest improvement on top of the
best existing scheduler, at a known cost to background work".

**Your simple table beats your full system. Then what did the machine learning achieve?**
The table needs to know each workload's class, and that comes from the Transformer; that is
where the gain comes from, and the Random Forest row shows the choice of classifier matters a
great deal. What does not add speed is the learned *policy* on top. We report that plainly.
The rest of the system (fingerprint and Guard) buys safety: worst window +3.5% instead of +97%.

**Why median and not mean?**
Both are shown. The mean (−10.5%) looks better but is pulled by a few very good windows. The
median is the more cautious figure, so it is the headline.

**Why only busy windows? Is that not picking the favourable cases?**
A prioritiser can only act when requests are queueing, so that is where the question is
meaningful. The random windows are reported too, on the same screen: median change 0, never
worse than +1.7%. And the choice of windows is by request count, made before any result was
known, not by outcome.

**What does p = 2.6e-06 mean exactly?**
The Wilcoxon signed-rank test takes the 50 per-window differences and asks: if there were no
real effect, so that a difference was equally likely to be positive or negative, how likely
is a pattern at least this one-sided? The answer is 0.0000026. It needs no assumption about
the shape of the data, which suits latencies.

**Background work is 19% slower, in the worst case far more. Is that acceptable?**
That is the intended trade: a backup or a log write has nobody waiting for it. The protection
against going too far is threefold: mq-deadline's 10-second rule, the starvation promotion at
500 ms, and the P0 cap. Whether the trade is acceptable depends on the system; the result
states both sides so that the reader can judge.

**Why is the Random Forest so bad in the full system?**
Its decisions are hard thresholds on features, so a workload near a threshold flips class
from cycle to cycle, and with it the priority. The Transformer gives smoother probabilities.
One window went badly wrong (+419%), which pulls the mean positive.

**Three robustness tests were not run. Why list them?**
They were planned. The data contains no window with a sudden shift or with all workloads
critical, so they could not be run. Listing them as "not run" is more honest than dropping
them.

**Did you tune on the test data?**
Design decisions (the Guard's diversity rule, the label cost) were made on the validation
period with a separate experiment. One exception is documented: the "bypass when only one
workload is present" rule was added after a safety test on the test period failed.

---

## Step 10 — Summary

### What is on the screen

1. **The pipeline as a table,** one row per block, with one measured number each.
2. **The RESULT panel.**
3. **Three lines:** Built, Shown, Honest.
4. **Where to look next.**

```
block                  what it is                                              measured
DATASET                8 MSR Cambridge volumes, one week                       95,179,296 requests
 -> DEVICES            5 shared devices (1 held out for testing)               time split 70% / 15% / 15%
 -> [1] OBSERVER       12 features + 32 tokens per workload, 60 system stats   4.1 ms per cycle
 -> [2] CLASSIFIER     Trace Transformer, 74,345 parameters                    macro-F1 0.927 (test period)
 -> [3] FINGERPRINTER  beta-VAE 60 -> 32, 8 known load patterns                silhouette 0.645, 7/32 units active
 -> [4] GUARD          9 rules, modes FULL / CLASS_ONLY / BYPASS               worst window +3.5% (without: +97%)
 -> [5] POLICY         MLP 38-64-32-4, trained on what-if simulation labels    accuracy 0.923 (validation)
 -> [6] ACTUATOR       priority -> mq-deadline class (only changes are sent)   0.3 ms per cycle
 -> [7] FEEDBACK       latency per request; starvation promotion               all tiers 14.5 ms of 500 ms
```

Each row repeats the one number that best describes that block, all seen on earlier screens.

### The three closing lines

- **Built:** a complete, reproducible pipeline from 95 million real requests to priorities on
  mq-deadline, with three models, none of them the Random Forest or DQN of the inspiration
  paper.
- **Shown:** urgent requests get faster than under plain mq-deadline in 43 of 50 busy
  windows (median −4.7%); background I/O pays for it, and the Guard keeps the worst case small.
- **Honest:** this is a trace-driven simulation, not a live kernel; the disk model missed its
  calibration target; the fixed class map alone does about as well as the learned policy.

### What to say

Read the three lines, in your own words, and stop. If you have thirty seconds more, add what
you would do next:

- run on a live Linux system (the actuator is designed but not implemented);
- more traces and more servers, so that the held-out device contains truly unseen workloads;
- a better disk model, or an SSD study;
- find out when a learned policy can beat the fixed table, for example with longer look-ahead
  in the what-if labels.

---

## C. The hardest questions, with answers

These are the questions most likely to decide the panel's opinion. Each answer is short on
purpose. Say it plainly and do not defend more than the evidence supports.

**1. Is this implemented in the Linux kernel?**
No. It is a trace-driven simulation: the requests are real recordings, the disk and the
scheduler are models. Trace-driven simulation is the standard method for comparing schedulers
on recorded workloads, because it is the only way to give every scheduler exactly the same
input. The step that would talk to Linux is designed and stubbed.

**2. How do you know the simulator is right?**
We checked it against the recorded response times and it does not match (correlation at most
0.21, target 0.85). So we claim only relative results: on the same simulated device, with the
same requests, one priority assignment against another.

**3. What is new compared with the paper that inspired you?**
The paper schedules the CPU, on synthetic data, with a Random Forest and a Deep Q-Network.
This project schedules disk I/O, on real traces, with a Transformer trained generatively, a
beta-VAE, and a policy trained on what-if simulation; and it adds a Guard, which the paper
has no equivalent of.

**4. Where is the generative AI?**
The classifier is pre-trained to predict the next request in a sequence, the same objective
as a language model; the VAE is a generative model of disk states. We also report that the
pre-training did not improve classification accuracy.

**5. Your result is 4.7%. Why should we be impressed?**
Because it is on top of the best scheduler available, it holds in 43 of 50 unseen windows,
and the cases that go wrong are small (+3.5% at worst). And because the project reports what
did not work as carefully as what did.

**6. Your fixed table beats your learned policy.**
Yes, at the median, by 2 percentage points. The labels explain why: the best priority
differs from the table in only 2.7% of cases, so there is almost nothing for a policy to
learn beyond the table. The class recognition is where the gain comes from, and that is
learned.

**7. Who decides what "latency-critical" means?**
We do, with five threshold rules, because the traces carry no application names. This is a
limitation. The final measure of the system is latency, which does not depend on whether the
label names are "right".

**8. Why should background work pay?**
Because someone is waiting for the urgent request and nobody is waiting for the backup.
Three mechanisms stop it going too far, and in the window shown no workload was starved.

**9. Is the unseen device really unseen?**
It is an unseen combination of volumes that also appear in training. Truly unseen workloads
would need more servers. Stated as a limitation.

**10. What was the hardest problem?**
Discovering that the first design could not produce any result: each volume ran alone on its
own disk, so there was nothing to prioritise. Fixing it meant building the shared devices
and changing the base scheduler from BFQ to mq-deadline with priority classes.

**11. How long does it take to run?**
The whole pipeline, about three hours on a 16 GB laptop without a GPU; the largest parts are
feature extraction (55 minutes) and label generation (about 53 minutes). Training the three
models takes about 22 minutes together.

**12. What would you do differently?**
Decide the evaluation scenario (shared devices) before building the models; obtain more
traces; and set the VAE's targets after looking at how correlated its inputs are.

---

## D. Numbers to remember

| What | Number |
|---|---|
| Requests in the dataset | 95,179,296 (8 volumes, 3 servers, 7 days, 0 malformed) |
| Shared devices | 5, one held out for testing |
| Split of the week | 70% train, 15% validation, 15% test, by time |
| Cycle | 500 ms |
| Features / tokens / system statistics | 12 per workload / 32 requests x 4 tokens / 60 for the disk |
| Transformer | 74,345 parameters, 2 layers, 4 heads |
| Classifier quality | macro-F1 0.927 (target 0.85); latency-critical recall 0.892 (target 0.90, missed) |
| Next-request accuracy | op 98%, size 83%, jump 54%, gap 69% |
| Fingerprint | 32 numbers, 7 active; 8 load patterns; silhouette 0.645 |
| Guard | 9 rules, 3 modes |
| Policy | MLP 38-64-32-4; accuracy 0.923; 50,000 what-if labels, 2.7% differ from the table |
| Overhead | 14.5 ms of each 500 ms cycle (3%) |
| **Headline** | **latency-critical P99: median −4.7%, mean −10.5%, 43 faster / 4 slower of 50, p = 2.6e-06** |
| Class map alone | median −6.6%, 47 faster / 1 slower |
| Cost | maintenance +5.6%, system +18.9% (median) |
| Other schedulers | noop +103%, kyber +160%, bfq +111% |
| Without the Guard | worst window +97% (with it +3.5%) |
| Random Forest in the system | mean +4.0%, worst window +419% |
| Typical load | median change 0%, worst +1.7% |
