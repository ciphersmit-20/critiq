# CritiQ v2 — results summary

_Generated 2026-10-02 02:41 UTC by `make research`. Do not edit by hand — edit the calculation scripts and regenerate._

## Setup

- Config hash `2c0478e27250`, code commit `189d0b70faef`.
- Models: `CipherSmit/critiq-v2-models` at commit `a321cf00466b43b3a06737f4f3ee2c505dbd2f50` (requested revision `main`).
- Traces (shared devices where configured): msr 5, fiu 0, alibaba 0.
- Saved runs: 1380 across 5 experiments; seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]; cycle 500 ms; device profile `hdd`.
- Main comparison (busy windows) and typical load (random windows): mq-deadline + CritiQ against plain mq-deadline, noop, Kyber, BFQ and mq-deadline with a static class map, on test-period segments (splits are by time; Alibaba is a hold-out dataset).

## Headline (busy periods: the busiest 10% of 10-minute windows of each test period)

- **P99, latency-critical requests:** mq-deadline + CritiQ 382.45 ms (95% CI 114.61–866.13) vs plain mq-deadline 410.06 ms (95% CI 137.43–893.15); change -6.7% over 50 segments.
- **P99, all requests:** mq-deadline + CritiQ 397.44 ms (95% CI 134.70–873.40) vs plain mq-deadline 385.79 ms (95% CI 125.88–853.97); change +3.0% over 50 segments.
- **Paired test, CritiQ (latency-critical P99 per segment, vs mq-deadline):** median change -4.7%, mean -10.5%, 43 better / 4 worse of 50, Wilcoxon p = 2.62e-06, rank-biserial r = -0.79.
- **Paired test, static class map alone (latency-critical P99 per segment, vs mq-deadline):** median change -6.6%, mean -12.3%, 47 better / 1 worse of 50, Wilcoxon p = 2.88e-08, rank-biserial r = -0.92.
- The means above average windows whose latencies differ by two orders of magnitude, so a few overloaded windows dominate them; the paired per-segment figures are the fairer measure.

### Who gains and who pays (busy periods, P99 change vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| static_map | latency_critical | 50 | -6.622 | -12.345 | -52.336 | 6.803 | 47 | 1 |
| static_map | interactive | 50 | -2.972 | -4.120 | -37.556 | 18.486 | 38 | 10 |
| static_map | throughput | 42 | -0.045 | 0.858 | -27.413 | 128.816 | 24 | 11 |
| static_map | maintenance | 43 | 6.128 | 33.781 | -9.056 | 465.738 | 5 | 30 |
| static_map | system | 50 | 18.667 | 97.808 | -8.198 | 2486.930 | 4 | 46 |
| static_map | all | 50 | 0.702 | 4.953 | -25.935 | 63.195 | 16 | 34 |
| critiq | latency_critical | 50 | -4.725 | -10.510 | -42.858 | 3.501 | 43 | 4 |
| critiq | interactive | 50 | -3.037 | -3.464 | -33.397 | 15.152 | 39 | 8 |
| critiq | throughput | 42 | -0.011 | 2.140 | -18.853 | 157.260 | 23 | 12 |
| critiq | maintenance | 43 | 5.570 | 29.434 | -9.056 | 332.801 | 6 | 29 |
| critiq | system | 50 | 18.936 | 114.818 | -8.198 | 3754.095 | 4 | 45 |
| critiq | all | 50 | 0.599 | 5.213 | -18.752 | 60.950 | 15 | 35 |

Negative = faster than plain mq-deadline. Latency-critical and interactive I/O gain; maintenance and system I/O (background work) pay for it.

### Other schedulers in this simulator (latency-critical P99 vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| noop | latency_critical | 50 | 102.699 | 429.501 | -48.589 | 8914.843 | 2 | 48 |
| noop | all | 50 | 98.391 | 308.177 | -35.956 | 3512.341 | 1 | 49 |
| kyber | latency_critical | 50 | 160.319 | 525.863 | -64.508 | 8227.756 | 1 | 49 |
| kyber | all | 50 | 132.438 | 451.339 | -40.127 | 4725.752 | 1 | 49 |
| bfq | latency_critical | 50 | 111.102 | 445.169 | -47.226 | 8951.424 | 2 | 48 |
| bfq | all | 50 | 83.205 | 307.662 | -35.278 | 3519.264 | 1 | 49 |

## Typical load (randomly chosen windows of the test period, P99 change vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| static_map | latency_critical | 47 | -0.003 | -3.598 | -34.469 | 0.392 | 25 | 1 |
| static_map | interactive | 49 | -0.358 | -3.138 | -17.126 | 0.000 | 32 | 0 |
| static_map | throughput | 14 | -0.302 | -4.477 | -26.863 | 0.569 | 7 | 1 |
| static_map | maintenance | 43 | 0.000 | 11.848 | -2.304 | 145.669 | 3 | 8 |
| static_map | system | 50 | 0.633 | 10.048 | -4.263 | 130.790 | 4 | 34 |
| static_map | all | 50 | 0.230 | 7.751 | -6.803 | 132.617 | 8 | 30 |
| critiq | latency_critical | 47 | -0.001 | -3.631 | -43.900 | 1.727 | 24 | 2 |
| critiq | interactive | 49 | -0.125 | -2.495 | -17.126 | 0.000 | 30 | 0 |
| critiq | throughput | 14 | -0.254 | -3.738 | -17.602 | 0.569 | 7 | 1 |
| critiq | maintenance | 43 | 0.000 | 11.491 | -2.304 | 145.669 | 3 | 8 |
| critiq | system | 50 | 0.423 | 9.631 | -9.417 | 121.539 | 6 | 30 |
| critiq | all | 50 | 0.243 | 7.068 | -6.803 | 122.530 | 7 | 29 |

Most random windows are lightly loaded, so the median change is close to zero.

## Robustness (never worse than mq-deadline + tolerance)

| test | segments | passed | pass | detail |
|---|---|---|---|---|
| cold_start | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 1.000 |
| unseen_alibaba | 0 | 0 | — | not run / no segments |
| unseen_hosts | 10 | 10 | True | worst CritiQ/mq-deadline P99 ratio 0.991 |
| sudden_shift | 0 | 0 | — | not run / no segments |
| homogeneous | 50 | 50 | True | worst CritiQ/mq-deadline P99 ratio 1.000; mean BYPASS share 91% |
| all_critical | 0 | 0 | — | not run / no segments |
| complex_mix | 10 | 10 | True | worst CritiQ/mq-deadline P99 ratio 1.000 |
| simulator_fidelity | 8 | 0 | False | median Pearson 0.061, Spearman 0.110 (target 0.85) |

## Ablations (busy periods, P99 change vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| homogeneous_bypass | latency_critical | 50 | -4.132 | -8.731 | -42.858 | 2.169 | 40 | 5 |
| homogeneous_bypass | all | 50 | 0.505 | 3.865 | -28.280 | 45.362 | 14 | 36 |
| no_change_detector | latency_critical | 50 | -4.988 | -10.729 | -42.858 | 2.169 | 44 | 3 |
| no_change_detector | all | 50 | 0.599 | 5.122 | -18.752 | 60.950 | 15 | 35 |
| no_guard | latency_critical | 50 | -4.947 | -8.197 | -42.858 | 96.981 | 42 | 5 |
| no_guard | all | 50 | 0.483 | 5.952 | -23.362 | 55.422 | 16 | 34 |
| no_vae | latency_critical | 50 | -4.931 | -8.644 | -42.858 | 96.981 | 45 | 3 |
| no_vae | all | 50 | 0.597 | 6.400 | -18.752 | 64.649 | 15 | 35 |
| critiq | latency_critical | 50 | -4.725 | -10.510 | -42.858 | 3.501 | 43 | 4 |
| critiq | all | 50 | 0.599 | 5.213 | -18.752 | 60.950 | 15 | 35 |
| plain_ae | latency_critical | 50 | -0.456 | -3.708 | -53.041 | 22.307 | 30 | 11 |
| plain_ae | all | 50 | 0.052 | 0.853 | -20.495 | 33.372 | 21 | 29 |
| rf_classifier | latency_critical | 50 | -2.739 | 3.956 | -31.083 | 418.702 | 37 | 10 |
| rf_classifier | all | 50 | 0.519 | 5.356 | -36.498 | 63.558 | 14 | 36 |
| single_window | latency_critical | 50 | -4.783 | -9.957 | -52.336 | 37.969 | 43 | 4 |
| single_window | all | 50 | 0.606 | 5.580 | -24.401 | 60.950 | 13 | 36 |
| static_map | latency_critical | 50 | -6.622 | -12.345 | -52.336 | 6.803 | 47 | 1 |
| static_map | all | 50 | 0.702 | 4.953 | -25.935 | 63.195 | 16 | 34 |

`static_map` uses the classifier and the class map only; each other arm is CritiQ with one part removed or swapped. The full per-class table is `research/results/tables/ablations.md`.

## Models

### Trace Transformer (Tier 2 classifier)

| metric | value | target |
|---|---|---|
| macro_f1 (test) | 0.9266784806704429 | 0.850 |
| latency_critical_recall | 0.8923311325545963 | 0.900 |
| macro_f1 on held-out traces | 0.9249428709644139 | — |
| linear probe on frozen pre-trained model (val macro_f1) | 0.779381297984736 | — |
| without pre-training (test macro_f1) | 0.9263400969541534 | — |
| next-request loss, nats (model) | 2.7761730839711705 | — |
| next-request loss, nats (most-common-value guess) | 5.93662669849005 | — |
| Random Forest baseline macro_f1 (test) | 0.9997413593139894 | — |
| agreement with Random Forest (test rows) | 0.947376984403691 | — |
| parameters | 74345 | — |
| inference_ms_500_actors | 40.95554997911677 | — |
| interactive precision/recall/F1 | 0.925 / 0.872 / 0.897 | — |
| latency_critical precision/recall/F1 | 0.808 / 0.892 / 0.848 | — |
| maintenance precision/recall/F1 | 0.868 / 0.990 / 0.925 | — |
| system precision/recall/F1 | 0.997 / 0.990 / 0.993 | — |
| throughput precision/recall/F1 | 0.944 / 0.995 / 0.969 | — |

### Random Forest (baseline classifier)

| metric | value | target |
|---|---|---|
| macro_f1 (test) | 0.9997413593139894 | 0.850 |
| latency_critical_recall | 0.999661418655832 | 0.900 |
| inference_ms_500_actors | 37.28474996751174 | — |
| msr_rule_agreement | — | — |
| interactive precision/recall/F1 | 1.000 / 1.000 / 1.000 | — |
| latency_critical precision/recall/F1 | 1.000 / 1.000 / 1.000 | — |
| maintenance precision/recall/F1 | 0.998 / 1.000 / 0.999 | — |
| system precision/recall/F1 | 1.000 / 1.000 / 1.000 | — |
| throughput precision/recall/F1 | 1.000 / 1.000 / 1.000 | — |

### beta-VAE

| variant | active_units | aux_r2_test | silhouette | ood_rate_test | ood_rate_holdout | recon_thr | maha_thr | epochs |
|---|---|---|---|---|---|---|---|---|
| vae | 7 | 0.011 | 0.645 | 0.008 | 0.007 | 4.700 | 6.408 | 57 |
| vae_plain | 32 | — | 0.196 | 0.010 | 0.009 | 0.133 | 4.940 | 40 |

### Policy MLP

| metric | value |
|---|---|
| accuracy | 0.9226174556476776 |
| macro_f1 | 0.8517023663347036 |
| evaluated on | val |
| accuracy | actor class interactive | 0.8479071694985495 |
| accuracy | actor class latency_critical | 0.7423076923076923 |
| accuracy | actor class maintenance | 0.9698189134808853 |
| accuracy | actor class system | 0.9852268730214562 |
| accuracy | actor class throughput | 0.8228279386712095 |

## Simulator fidelity

| trace | host | n_requests | n_idle | seek_ms_min | seek_ms_max | rotational_ms_avg | transfer_mb_s | fit_r2_idle | pearson | spearman | meets_target | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CAM-02-SRV-lvm0 | proj_0 | 2000000 | 570880 | 1.528 | 7.884 | 4.170 | 13.488 | -0.015 | 0.075 | 0.265 | False | — |
| CAM-02-SRV-lvm1 | proj_1 | 2000000 | 251326 | 0.000 | 7.584 | 2.965 | 38.493 | 0.002 | 0.155 | 0.321 | False | — |
| CAM-02-SRV-lvm2 | proj_2 | 2000000 | 185554 | 0.000 | 14.324 | 0.223 | 16.298 | 0.050 | -0.054 | -0.070 | False | — |
| CAM-02-SRV-lvm3 | proj_3 | 2000000 | 436716 | 0.000 | 3.597 | 1.179 | 32.079 | 0.172 | -0.170 | -0.444 | False | — |
| CAM-02-SRV-lvm4 | proj_4 | 2000000 | 156926 | 0.000 | 6.360 | 3.421 | 128.357 | 0.119 | 0.078 | -0.054 | False | — |
| CAM-USP-01-lvm0 | prn_0 | 2000000 | 369323 | 0.000 | 0.000 | 0.906 | 95.624 | 0.025 | 0.205 | 0.347 | False | — |
| CAM-USP-01-lvm1 | prn_1 | 2000000 | 533868 | 0.000 | 1.849 | 3.776 | 45.276 | 0.034 | -0.000 | -0.009 | False | — |
| CAMRESISAA02-lvm0 | prxy_0 | 2000000 | 1501612 | 0.000 | 0.000 | 0.133 | 16.223 | 0.057 | 0.047 | 0.230 | False | — |

## Overhead

| tier | mean_ms | p50_ms | p99_ms |
|---|---|---|---|
| t1_observer | 4.097 | 3.452 | 19.707 |
| inference | 8.716 | 5.779 | 50.959 |
| t2_classifier | 0.030 | 0.028 | 0.081 |
| t3_fingerprinter | 0.009 | 0.009 | 0.027 |
| t4_guard | 0.133 | 0.127 | 0.377 |
| t5_policy | 0.039 | 0.035 | 0.107 |
| t6_actuator | 0.306 | 0.224 | 2.064 |
| t7_feedback | 1.130 | 0.938 | 3.618 |
| total | 14.461 | 10.902 | 60.406 |

## Remote API vs hub_local

_Not available yet (api_consistency.csv missing: needs a running Space)._

## Missed targets

- Classifier: latency_critical_recall (macro-F1 0.927, LC recall 0.892).
- beta-VAE: active_units, aux_r2_test.
- Simulator calibration: 8/8 hosts below the 0.85 correlation target (proj_0, proj_1, proj_2, proj_3, proj_4, prn_0, prn_1, prxy_0).
- Robustness test **simulator_fidelity** failed: median Pearson 0.061, Spearman 0.110 (target 0.85).

## Limitations

- **MSR-only build.** FIU traces were not available, so class labels are transparent behaviour rules over the 12 actor features (labeling.behavior_rules). The Random Forest baseline reads those same features and simply re-learns the rules, so its score is not evidence of learning. The Trace Transformer reads only raw request sequences, so its score shows how well request order alone reveals the rule class - but the classes themselves remain rule-defined, not ground truth about applications.
- **Shared devices are a modelling choice.** Each MSR volume was recorded on its own storage. Here several volumes are replayed together, at their recorded times, on one simulated disk array sized from the offered load (config section `devices`), to create the contention that prioritisation is about. The 'unseen' test uses a device held out of training; its volumes also occur on training devices in other combinations.
- Results come from a trace-driven simulator. The Linux schedulers are approximations (no request merging, no BFQ idling/anticipation, Kyber throttles on total latency because the simulated device has no internal queue). See the calibration table for how closely the device model follows MSR's recorded latencies.
- Priority labels come from counterfactual simulation with a short horizon (cost.horizon_cycles) under the approximate scheduler model, and exist only for train/validation periods. The label cost treats maintenance and system I/O as delay-tolerant (cost.tolerant_slowdown) and keeps the default priority unless another one lowers the cost by more than cost.min_gain; both values are assumptions, and they decide how much background I/O is slowed to speed up latency-critical I/O. Per-class results are reported so that cost is visible.
- FIU and Alibaba text formats were implemented from the project specification; check `format_verified` in each trace's meta.json and the parser notes in the README.
- Block traces carry no sync flag; Kyber's sync-write domain uses a size threshold instead.
- The Page-Hinkley detector with the specified delta/threshold raises roughly one false alarm per ~1,500 stationary cycles, each costing a few CLASS-ONLY cycles.
- Track B (live Linux daemon) is not implemented; the live actuator is a documented stub.
