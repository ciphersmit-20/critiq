# Hugging Face links

CritiQ keeps its prepared data, trained models and inference API on Hugging Face.
Fill in `<hf-username>` here **and** in `configs/default.yaml` (`huggingface:` section)
once the repos exist. Never put a token in this file — use the `HF_TOKEN`
environment variable locally and Colab `userdata.get("HF_TOKEN")` in notebooks.

| What | Repo / URL | Created in phase | Status |
|---|---|---|---|
| Dataset repo (private) | `https://huggingface.co/datasets/<hf-username>/critiq-v2-data` | 5 (stage 1), 7 (stage 2) | not created |
| Model repo | `https://huggingface.co/<hf-username>/critiq-v2-models` | 6 (rf/), 8 (vae/, vae_plain/), 9 (mlp/) | not created |
| Space (REST API) | `https://huggingface.co/spaces/<hf-username>/critiq-v2-api` | 9 | not created |
| Space base URL | `https://<hf-username>-critiq-v2-api.hf.space` | 9 | — |

## Pinned model revision for final experiments

`model_revision: main` → replace with a commit hash before the final `make research` run.

| Component | Commit | Key metrics |
|---|---|---|
| rf/ | — | — |
| vae/ | — | — |
| vae_plain/ | — | — |
| mlp/ | — | — |

## API endpoints (served by the Space, see `critiq-colab/hf_space/`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, model revision, loaded components |
| GET | `/v1/spec` | feature orders, classes, thresholds, versions |
| POST | `/v1/classify` | Random Forest class, confidence, margin, probabilities per actor |
| POST | `/v1/fingerprint` | beta-VAE fingerprint, reconstruction error, Mahalanobis distance, cluster, predicted P99, OOD flags |
| POST | `/v1/policy` | MLP priority P0–P3 per actor |
| POST | `/v1/infer_cycle` | all of the above for one 500 ms cycle in a single call |

Interactive docs: `<space base URL>/docs` once the Space is running.
