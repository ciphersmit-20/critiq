# Hugging Face links

CritiQ keeps its prepared data, trained models and inference API on Hugging Face under the
account **CipherSmit**. Never put a token in this file or in chat — log in once on the
machine with:

```bash
python -c "from huggingface_hub import login; login(token=input('Paste token: ').strip(), add_to_git_credential=False)"
```

| What | Link | Created by | Status |
|---|---|---|---|
| Dataset repo (private) | https://huggingface.co/datasets/CipherSmit/critiq-v2-data | `critiq hub push-data --stage 1/2` (or `critiq run-all`) | pushed (2 Oct 2026) |
| Model repo | https://huggingface.co/CipherSmit/critiq-v2-models | notebooks 01–03 (or `critiq run-all`) | `seq/`, `rf/`, `vae/`, `vae_plain/`, `mlp/` pushed (2 Oct 2026) |
| Space (REST API) | https://huggingface.co/spaces/CipherSmit/critiq-v2-api | notebook 04 (or `critiq run-all`) | **not deployed** — see below |
| API base URL | https://ciphersmit-critiq-v2-api.hf.space | — | not live |

**Space status.** Creating the Docker Space was refused with HTTP 402: on this account Hugging
Face requires a PRO subscription to host a Docker Space. The pipeline was therefore run with
`run-all --no-deploy`: every experiment uses the same weights locally (`hub_local`), and the
`api_consistency` experiment was not run. The API code is covered by the in-process tests
(`tests/test_space_api.py`, `tests/test_sequence_classifier.py`). To deploy later, after
enabling Spaces for the account: `python -m critiq.cli run-all --restart-from deploy`.

The stage-1 upload holds the sampled training sequences only; the full actor-feature tables
stay local (`labeling.upload_actor_tables`), and stage 2 holds a seeded sample of the system
statistics (`labeling.system_rows_pushed`) — the uplink here is about 95 KB/s.

## Pinned model revision for final experiments

`huggingface.model_revision` in `configs/default.yaml` is `main` until the models are final;
`critiq run-all` records the exact commit it pulled in `data/models/current.json` and in every
run's `run.json`. Pin that commit for the final `make research`.

## API endpoints (see `critiq-colab/hf_space/`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, model revision, loaded components |
| GET | `/v1/spec` | feature orders, classes, thresholds, versions |
| POST | `/v1/classify` | Trace Transformer class, confidence, margin, probabilities per actor (send `features` and request `tokens`) |
| POST | `/v1/fingerprint` | beta-VAE fingerprint, reconstruction error, Mahalanobis distance, cluster, predicted P99, OOD flags |
| POST | `/v1/policy` | MLP priority P0–P3 per actor |
| POST | `/v1/infer_cycle` | all of the above for one 500 ms cycle in a single call |

Interactive docs: https://ciphersmit-critiq-v2-api.hf.space/docs (once running).
