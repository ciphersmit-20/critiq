# CritiQ v2 — results summary

_Generated 2026-10-02 01:35 UTC by `make research`. Do not edit by hand — edit the calculation scripts and regenerate._

## Setup

- Config hash `e2451eccc6a4`, code commit `61515109d9ee`.
- Models: `CipherSmit/critiq-v2-models` at commit `a321cf00466b43b3a06737f4f3ee2c505dbd2f50` (requested revision `main`).
- Traces (shared devices where configured): msr 5, fiu 0, alibaba 0.
- Saved runs: 695 across 5 experiments; seeds [42, 43, 44, 45, 46]; cycle 500 ms; device profile `hdd`.
- Main comparison (busy windows) and typical load (random windows): mq-deadline + CritiQ against plain mq-deadline, noop, Kyber, BFQ and mq-deadline with a static class map, on test-period segments (splits are by time; Alibaba is a hold-out dataset).

## Headline (busy periods: the busiest 10% of 10-minute windows of each test period)

- **P99, latency-critical requests:** mq-deadline + CritiQ 196.58 ms (95% CI 81.48–348.28) vs plain mq-deadline 222.24 ms (95% CI 95.12–387.42); change -11.5% over 25 segments.
- **P99, all requests:** mq-deadline + CritiQ 212.29 ms (95% CI 93.96–357.44) vs plain mq-deadline 199.78 ms (95% CI 81.97–353.79); change +6.3% over 25 segments.
- **Paired test, CritiQ (latency-critical P99 per segment, vs mq-deadline):** median change -4.6%, mean -10.7%, 21 better / 2 worse of 25, Wilcoxon p = 0.000735, rank-biserial r = -0.80.
- **Paired test, static class map alone (latency-critical P99 per segment, vs mq-deadline):** median change -6.5%, mean -11.6%, 23 better / 0 worse of 25, Wilcoxon p = 2.7e-05, rank-biserial r = -1.00.
- The means above average windows whose latencies differ by two orders of magnitude, so a few overloaded windows dominate them; the paired per-segment figures are the fairer measure.

### Who gains and who pays (busy periods, P99 change vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| static_map | latency_critical | 25 | -6.536 | -11.641 | -41.745 | 0.000 | 23 | 0 |
| static_map | interactive | 25 | -2.592 | -4.456 | -21.212 | 2.827 | 20 | 4 |
| static_map | throughput | 20 | -0.537 | 3.259 | -27.413 | 128.816 | 12 | 6 |
| static_map | maintenance | 21 | 6.315 | 40.426 | -1.489 | 465.738 | 2 | 15 |
| static_map | system | 25 | 18.179 | 46.467 | -2.722 | 189.867 | 2 | 23 |
| static_map | all | 25 | 0.756 | 5.629 | -15.950 | 45.391 | 6 | 19 |
| critiq | latency_critical | 25 | -4.565 | -10.697 | -41.745 | 3.501 | 21 | 2 |
| critiq | interactive | 25 | -2.970 | -3.562 | -22.751 | 7.999 | 21 | 3 |
| critiq | throughput | 20 | -0.044 | 4.722 | -27.413 | 157.260 | 11 | 7 |
| critiq | maintenance | 21 | 6.315 | 33.227 | -1.489 | 332.801 | 3 | 15 |
| critiq | system | 25 | 18.909 | 43.276 | -2.722 | 169.436 | 2 | 23 |
| critiq | all | 25 | 0.678 | 5.788 | -15.990 | 44.230 | 6 | 19 |

Negative = faster than plain mq-deadline. Latency-critical and interactive I/O gain; maintenance and system I/O (background work) pay for it.

### Other schedulers in this simulator (latency-critical P99 vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| noop | latency_critical | 25 | 121.698 | 628.188 | -47.226 | 8914.843 | 1 | 24 |
| noop | all | 25 | 132.334 | 404.059 | 18.140 | 3512.341 | 0 | 25 |
| kyber | latency_critical | 25 | 251.803 | 714.709 | 34.591 | 8227.756 | 0 | 25 |
| kyber | all | 25 | 165.145 | 561.969 | 32.735 | 3165.863 | 0 | 25 |
| bfq | latency_critical | 25 | 137.546 | 642.482 | -47.226 | 8951.424 | 1 | 24 |
| bfq | all | 25 | 105.695 | 394.605 | 19.092 | 3519.264 | 0 | 25 |

## Typical load (randomly chosen windows of the test period)

- **P99, latency-critical requests:** mq-deadline + CritiQ 40.65 ms (95% CI 27.01–56.28) vs plain mq-deadline 42.16 ms (95% CI 28.50–58.02); change -3.6% over 25 segments.
- **P99, all requests:** mq-deadline + CritiQ 50.27 ms (95% CI 34.92–67.91) vs plain mq-deadline 46.91 ms (95% CI 33.58–61.63); change +7.2% over 25 segments.

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| static_map | latency_critical | 25 | -0.003 | -3.199 | -33.662 | 0.000 | 14 | 0 |
| static_map | interactive | 25 | -0.144 | -1.523 | -9.899 | 0.000 | 17 | 0 |
| static_map | throughput | 5 | -1.561 | -9.492 | -26.863 | 0.000 | 4 | 0 |
| static_map | maintenance | 24 | 0.000 | 3.978 | -0.144 | 95.062 | 1 | 2 |
| static_map | system | 25 | 0.340 | 4.936 | -4.263 | 30.387 | 3 | 17 |
| static_map | all | 25 | 0.156 | 3.224 | -0.889 | 24.849 | 3 | 16 |
| critiq | latency_critical | 25 | -0.003 | -3.199 | -33.662 | 0.000 | 14 | 0 |
| critiq | interactive | 25 | -0.144 | -1.489 | -9.899 | 0.000 | 17 | 0 |
| critiq | throughput | 5 | -1.561 | -9.492 | -26.863 | 0.000 | 4 | 0 |
| critiq | maintenance | 24 | 0.000 | 3.978 | -0.144 | 95.062 | 1 | 2 |
| critiq | system | 25 | 0.759 | 4.967 | -4.263 | 30.387 | 3 | 18 |
| critiq | all | 25 | 0.229 | 3.258 | -0.889 | 24.781 | 3 | 17 |

## Robustness (never worse than mq-deadline + tolerance)

| test | segments | passed | pass | detail |
|---|---|---|---|---|
| cold_start | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 1.000 |
| unseen_alibaba | 0 | 0 | — | not run / no segments |
| unseen_hosts | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 0.975 |
| sudden_shift | 0 | 0 | — | not run / no segments |
| homogeneous | 25 | 25 | True | worst CritiQ/mq-deadline P99 ratio 1.000; mean BYPASS share 0% |
| all_critical | 0 | 0 | — | not run / no segments |
| complex_mix | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 1.000 |
| simulator_fidelity | 8 | 0 | False | median Pearson 0.061, Spearman 0.110 (target 0.85) |

## Ablations (busy periods, P99 change vs plain mq-deadline, per segment)

| arm | class | segments | median_change_pct | mean_change_pct | best_pct | worst_pct | better | worse |
|---|---|---|---|---|---|---|---|---|
| homogeneous_bypass | latency_critical | 25 | -1.916 | -7.621 | -31.453 | 0.358 | 18 | 3 |
| homogeneous_bypass | all | 25 | 0.639 | 3.720 | -28.280 | 38.154 | 5 | 20 |
| no_change_detector | latency_critical | 25 | -5.313 | -11.109 | -41.745 | 0.237 | 22 | 1 |
| no_change_detector | all | 25 | 0.678 | 5.596 | -15.990 | 44.230 | 6 | 19 |
| no_guard | latency_critical | 25 | -4.081 | -4.985 | -41.745 | 96.981 | 20 | 3 |
| no_guard | all | 25 | 0.678 | 7.569 | -4.862 | 41.900 | 7 | 18 |
| no_vae | latency_critical | 25 | -6.058 | -6.688 | -41.745 | 96.981 | 22 | 1 |
| no_vae | all | 25 | 0.674 | 7.926 | -4.623 | 45.391 | 7 | 18 |
| critiq | latency_critical | 25 | -4.565 | -10.697 | -41.745 | 3.501 | 21 | 2 |
| critiq | all | 25 | 0.678 | 5.788 | -15.990 | 44.230 | 6 | 19 |
| plain_ae | latency_critical | 25 | -0.007 | -1.915 | -21.380 | 10.737 | 13 | 5 |
| plain_ae | all | 25 | 0.123 | 0.949 | -8.885 | 13.844 | 8 | 17 |
| rf_classifier | latency_critical | 25 | -1.916 | -3.483 | -26.608 | 18.811 | 16 | 7 |
| rf_classifier | all | 25 | 0.491 | 6.804 | -5.277 | 45.370 | 6 | 19 |
| single_window | latency_critical | 25 | -6.058 | -9.692 | -41.745 | 37.969 | 22 | 1 |
| single_window | all | 25 | 0.739 | 6.154 | -15.990 | 44.230 | 6 | 19 |
| static_map | latency_critical | 25 | -6.536 | -11.641 | -41.745 | 0.000 | 23 | 0 |
| static_map | all | 25 | 0.756 | 5.629 | -15.950 | 45.391 | 6 | 19 |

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
| t1_observer | 3.956 | 3.200 | 19.770 |
| inference | 8.985 | 5.865 | 52.125 |
| t2_classifier | 0.030 | 0.029 | 0.084 |
| t3_fingerprinter | 0.009 | 0.009 | 0.028 |
| t4_guard | 0.136 | 0.129 | 0.386 |
| t5_policy | 0.041 | 0.036 | 0.110 |
| t6_actuator | 0.293 | 0.199 | 2.043 |
| t7_feedback | 1.111 | 0.913 | 3.586 |
| total | 14.561 | 10.893 | 60.343 |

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
