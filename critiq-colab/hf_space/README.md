---
title: CritiQ v2 API
emoji: 💽
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# CritiQ v2 inference API

Serves the CritiQ v2 models (Trace Transformer classifier, beta-VAE fingerprinter,
policy MLP) from the model repo set in the Space variables `MODEL_REPO` and
`MODEL_REVISION`. All artifacts are loaded at startup; the Space fails fast if
any are missing. Every response includes `model_revision`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, model revision, loaded components |
| GET | `/v1/spec` | feature orders, classes, thresholds, versions |
| POST | `/v1/classify` | class, confidence, margin, probabilities per actor (each actor sends `features` and its request `tokens`) |
| POST | `/v1/fingerprint` | fingerprint, reconstruction error, Mahalanobis distance, cluster, predicted P99, OOD flags |
| POST | `/v1/policy` | MLP priority per actor |
| POST | `/v1/infer_cycle` | all of the above for one cycle in a single call |

Interactive docs: `/docs`. The Space never decides FULL / CLASS-ONLY / BYPASS —
the Guard in `critiq-main` does.
