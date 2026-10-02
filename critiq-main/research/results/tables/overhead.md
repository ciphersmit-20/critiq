# Per-cycle overhead per tier (1,090,065 cycles)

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
