# Per-cycle overhead per tier (547,643 cycles)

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
