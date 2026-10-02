# Paired comparison vs mq-deadline (P99 of latency-critical requests per segment)

| arm | scope | pairs | median_rel_change_pct | mean_rel_change_pct | wins | losses | wilcoxon_p | rank_biserial | note |
|---|---|---|---|---|---|---|---|---|---|
| critiq | all datasets | 25 | -4.565 | -10.697 | 21 | 2 | 0.001 | -0.804 |  |
| critiq | msr | 25 | -4.565 | -10.697 | 21 | 2 | 0.001 | -0.804 |  |
| static_map | all datasets | 25 | -6.536 | -11.641 | 23 | 0 | 0.000 | -1.000 |  |
| static_map | msr | 25 | -6.536 | -11.641 | 23 | 0 | 0.000 | -1.000 |  |
