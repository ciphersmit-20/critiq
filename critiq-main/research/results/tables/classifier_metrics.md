# Trace Transformer classifier (msr test period)

| metric | value | target |
|---|---|---|
| macro_f1 (test) | 0.927 | 0.850 |
| latency_critical_recall | 0.892 | 0.900 |
| macro_f1 on held-out traces | 0.925 | — |
| linear probe on frozen pre-trained model (val macro_f1) | 0.779 | — |
| without pre-training (test macro_f1) | 0.926 | — |
| next-request loss, nats (model) | 2.776 | — |
| next-request loss, nats (most-common-value guess) | 5.937 | — |
| Random Forest baseline macro_f1 (test) | 1.000 | — |
| agreement with Random Forest (test rows) | 0.947 | — |
| parameters | 74345 | — |
| inference_ms_500_actors | 40.956 | — |
| interactive precision/recall/F1 | 0.925 / 0.872 / 0.897 | — |
| latency_critical precision/recall/F1 | 0.808 / 0.892 / 0.848 | — |
| maintenance precision/recall/F1 | 0.868 / 0.990 / 0.925 | — |
| system precision/recall/F1 | 0.997 / 0.990 / 0.993 | — |
| throughput precision/recall/F1 | 0.944 / 0.995 / 0.969 | — |
