# Paired comparison vs mq-deadline (P99 of latency-critical requests per segment)

| arm | scope | pairs | median_rel_change_pct | mean_rel_change_pct | wins | losses | wilcoxon_p | rank_biserial | note |
|---|---|---|---|---|---|---|---|---|---|
| critiq | all datasets | 50 | -4.725 | -10.510 | 43 | 4 | 0.000 | -0.787 |  |
| critiq | msr | 50 | -4.725 | -10.510 | 43 | 4 | 0.000 | -0.787 |  |
| static_map | all datasets | 50 | -6.622 | -12.345 | 47 | 1 | 0.000 | -0.920 |  |
| static_map | msr | 50 | -6.622 | -12.345 | 47 | 1 | 0.000 | -0.920 |  |
