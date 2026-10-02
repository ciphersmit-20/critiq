# Robustness tests (pass = never worse than mq-deadline + tolerance)

| test | segments | passed | pass | detail |
|---|---|---|---|---|
| cold_start | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 1.000 |
| unseen_alibaba | 0 | 0 | None | not run / no segments |
| unseen_hosts | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 0.975 |
| sudden_shift | 0 | 0 | None | not run / no segments |
| homogeneous | 25 | 25 | True | worst CritiQ/mq-deadline P99 ratio 1.000; mean BYPASS share 0% |
| all_critical | 0 | 0 | None | not run / no segments |
| complex_mix | 5 | 5 | True | worst CritiQ/mq-deadline P99 ratio 1.000 |
| simulator_fidelity | 8 | 0 | False | median Pearson 0.061, Spearman 0.110 (target 0.85) |
