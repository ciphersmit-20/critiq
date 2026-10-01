# CritiQ v2 — Colab training and deployment

Only model training and the API deployment live here, as four Colab notebooks. They read
prepared data from the **private Hugging Face dataset repo** (pushed by `critiq-main`) and
push trained models to the **Hugging Face model repo**.

| Order | Notebook | Trains / does | Needs first | Pushes |
|---|---|---|---|---|
| 1 | `01_train_classifier.ipynb` | Trace Transformer (Tier 2): generative pre-training + fine-tuning; Random Forest baseline | stage-1 data | `seq/`, `rf/` |
| 2 | `02_train_beta_vae.ipynb` | beta-VAE + `vae_plain` ablation (Tier 3) | stage-2 data built with this classifier | `vae/`, `vae_plain/` |
| 3 | `03_train_policy_mlp.ipynb` | policy MLP (Tier 5) | `vae/` on the model repo | `mlp/` |
| 4 | `04_deploy_hf_space.ipynb` | Docker Space serving all three | `seq/`, `vae/`, `mlp/` | the Space |

Training is strictly sequential, like the runtime pipeline: classifier → beta-VAE → MLP. Between
notebook 1 and 2 you go back to the laptop (`critiq hub pull-models`, `critiq labels
priority`, `critiq hub push-data --stage 2`). Notebook 2 stops if the data was built with a
different classifier than the one on the model repo.

## Opening a notebook in Colab

1. Go to https://colab.research.google.com → **GitHub** tab → paste
   `https://github.com/spinaprinceps/CritQ` → pick the notebook under `critiq-colab/notebooks/`.
   (Or upload the `.ipynb` file.)
2. **Runtime → Change runtime type → CPU** is enough. No GPU is needed; the models are small.
3. Add your token once: click the **key icon (Secrets)** in the left bar → add `HF_TOKEN` with a
   Hugging Face **write** token → enable notebook access. The notebooks read it with
   `userdata.get("HF_TOKEN")`; never paste a token into a cell.
4. In the first code cell (`CONFIG`) replace `<hf-username>` with your Hugging Face username.
5. **Runtime → Run all.** Each notebook runs top to bottom on a fresh runtime: it installs
   pinned packages, clones this repository to import `critiq_models`, loads the data, trains,
   evaluates, checks quality targets (a missed target prints a WARNING — it is never silent),
   exports and pushes, then prints a summary with the commit hash.

Set `"dry_run": True` in `CONFIG` to train and save under `outputs/` without pushing.

## Folders

| Folder | Contents |
|---|---|
| `critiq_models/` | The single source of model code: `feature_spec.py` (feature order), `architectures.py` (BetaVAE, PolicyMLP), `io.py` (safetensors / skops / JSON), `runtime.py` (inference shared by the Space and `hub_local`). `critiq-main` vendors an identical copy (checked by a test). |
| `notebooks/` | The four notebooks (outputs cleared). |
| `tools/build_notebooks.py` | Generates the notebooks so their shared cells stay identical. Edit it, then `python tools/build_notebooks.py`. |
| `hf_space/` | FastAPI app + Dockerfile uploaded to the Space by notebook 4 (which copies `critiq_models/` into `hf_space/app/`). |
| `model_cards/` | Model-card template the notebooks fill with metrics. |

## API (served by the Space)

`GET /health`, `GET /v1/spec`, `POST /v1/classify`, `POST /v1/fingerprint`, `POST /v1/policy`,
`POST /v1/infer_cycle` — see `hf_space/README.md`. Every response carries `model_revision`.

## Version pins

`scikit-learn==1.7.1` must be the same in the notebooks, the Space (`hf_space/requirements.txt`)
and `critiq-main`, or the skops Random Forest file will not load. Notebook 4 warns if they differ.
