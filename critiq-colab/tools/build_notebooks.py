"""Generate the four Colab notebooks (nbformat 4, outputs cleared).

The notebooks are the deliverable; this script keeps their shared cells
(setup, data access, push, model card) identical. Edit here, then run::

    python tools/build_notebooks.py

Every notebook reads ``CONFIG`` overrides from the ``CRITIQ_NB_OVERRIDES``
environment variable (JSON). ``critiq-main/tests/test_notebooks.py`` uses that to
execute the notebooks locally on synthetic data with ``dry_run=True``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parents[1]
NB_DIR = HERE / "notebooks"

PINNED = '["scikit-learn==1.7.1", "skops==0.16.0", "safetensors==0.5.3", "huggingface_hub==0.34.3"]'

SETUP = f'''# --- Setup: pinned dependencies, Hugging Face login, project code ---
import json, os, subprocess, sys, time, warnings
from pathlib import Path

CONFIG.update(json.loads(os.environ.get("CRITIQ_NB_OVERRIDES", "{{}}")))
SEED = int(CONFIG["seed"])
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{PINNED}], check=True)
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")          # Colab: key icon -> add secret HF_TOKEN
    if not Path("CritQ").exists():
        subprocess.run(["git", "clone", "--depth", "1", CONFIG["project_repo"], "CritQ"], check=True)
    PROJECT = Path("CritQ").resolve()
else:
    from huggingface_hub import get_token
    HF_TOKEN = os.environ.get("HF_TOKEN") or get_token()   # local runs: env var or saved `login()`, never hard-coded
    PROJECT = Path(CONFIG.get("project_dir") or Path.cwd().resolve().parents[1])
sys.path.insert(0, str(PROJECT / "critiq-colab"))

import numpy as np
import pandas as pd
import matplotlib
if not IN_COLAB:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from huggingface_hub import HfApi, hf_hub_download, login, snapshot_download

import critiq_models
from critiq_models import feature_spec as fs
from critiq_models import io as mio

if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)
api = HfApi(token=HF_TOKEN)
OUT = Path(CONFIG.get("output_dir") or "outputs")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)
print(f"critiq_models spec {{fs.SPEC_VERSION}} | Colab: {{IN_COLAB}} | dry_run: {{CONFIG['dry_run']}} | outputs: {{OUT}}")
'''

HELPERS = '''# --- Helpers shared by all notebooks ---
def dataset_root(patterns):
    """Local folder holding the requested files of the private dataset repo."""
    if CONFIG.get("local_data_dir"):
        return Path(CONFIG["local_data_dir"])
    return Path(snapshot_download(CONFIG["dataset_repo"], repo_type="dataset", allow_patterns=patterns,
                                  token=HF_TOKEN))


def models_root(patterns):
    """Local folder holding the requested files of the model repo (at its current main)."""
    if CONFIG.get("local_models_dir"):
        return Path(CONFIG["local_models_dir"])
    return Path(snapshot_download(CONFIG["model_repo"], allow_patterns=patterns, token=HF_TOKEN))


def rf_file_id(revision):
    info = api.get_paths_info(CONFIG["model_repo"], ["rf/model.skops"], revision=revision)[0]
    return info.lfs.sha256 if getattr(info, "lfs", None) else info.blob_id


def check_rf_revision(rf_revision):
    """Stop if the data was built with a different RF than the one now on the model repo."""
    if CONFIG.get("local_models_dir"):
        expected = f"local:{Path(CONFIG['local_models_dir']).name}"
        ok = rf_revision == expected
    else:
        ok = rf_file_id(rf_revision) == rf_file_id("main")
    if not ok:
        raise RuntimeError(f"STOP: stage-2 data was built with RF revision {rf_revision}, which differs from "
                           "the RF on the model repo. Re-run `critiq hub pull-models`, `critiq labels priority` "
                           "and `critiq hub push-data --stage 2`, then this notebook.")
    print(f"RF revision check passed ({rf_revision})")


def save_fig(fig, name, subdir):
    d = OUT / subdir / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")


def quality_gate(checks):
    """checks: list of (name, value, target, higher_is_better). Prints PASS/WARNING; never silent."""
    failed = []
    for name, value, target, higher in checks:
        ok = (value >= target) if higher else (value <= target)
        print(f"{'PASS   ' if ok else 'WARNING'} {name}: {value:.4f} (target {'>=' if higher else '<='} {target})")
        if not ok:
            failed.append(name)
    if failed:
        warnings.warn(f"quality targets missed: {failed} - report this honestly in research/reports/SUMMARY.md")
    return failed


def push_component(folder, subdir, message):
    """Upload one component folder to the model repo; returns the commit hash (None in dry run)."""
    if CONFIG["dry_run"]:
        print(f"dry run: would push {folder} -> {CONFIG['model_repo']}/{subdir}")
        return None
    api.create_repo(CONFIG["model_repo"], exist_ok=True, private=CONFIG.get("private_models", False))
    info = api.upload_folder(folder_path=str(folder), repo_id=CONFIG["model_repo"], path_in_repo=subdir,
                             commit_message=message)
    print(f"pushed {subdir}/ -> {info.oid}")
    return info.oid


def update_model_card():
    """Render model_cards/critiq-v2-models.md with every component's metrics and push it as README.md."""
    template = (PROJECT / "critiq-colab" / "model_cards" / "critiq-v2-models.md").read_text(encoding="utf-8")
    sections = []
    for comp in ("rf", "vae", "vae_plain", "mlp"):
        local = OUT / comp / "metrics.json"
        metrics = None
        if local.is_file():
            metrics = json.loads(local.read_text())
        elif not CONFIG["dry_run"]:
            try:
                metrics = json.loads(Path(hf_hub_download(CONFIG["model_repo"], f"{comp}/metrics.json",
                                                          token=HF_TOKEN)).read_text())
            except Exception:  # component not trained yet
                metrics = None
        if metrics:
            flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}
            rows = "\\n".join(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |"
                             for k, v in sorted(flat.items()))
            sections.append(f"### {comp}/\\n\\n| metric | value |\\n|---|---|\\n{rows}\\n")
    card = (template.replace("{{MODEL_REPO}}", CONFIG["model_repo"])
                    .replace("{{DATASET_REPO}}", CONFIG["dataset_repo"])
                    .replace("{{METRICS}}", "\\n".join(sections) or "_No metrics yet._"))
    (OUT / "README.md").write_text(card, encoding="utf-8")
    if not CONFIG["dry_run"]:
        api.upload_file(path_or_fileobj=str(OUT / "README.md"), path_in_repo="README.md",
                        repo_id=CONFIG["model_repo"], commit_message="update model card")
    print("model card updated" + (" (dry run, local only)" if CONFIG["dry_run"] else ""))
'''

COMMON_CONFIG = '''    "dataset_repo": "spinaprinceps/critiq-v2-data",
    "model_repo": "spinaprinceps/critiq-v2-models",
    "project_repo": "https://github.com/spinaprinceps/CritQ.git",
    "seed": 42,
    "private_models": False,
    "dry_run": False,          # True: train and save locally, push nothing
    "local_data_dir": None,    # offline testing: folder with staged dataset files
    "local_models_dir": None,  # offline testing: folder with model-repo layout
    "output_dir": None,        # default ./outputs
'''


def md(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip())


# ---------------------------------------------------------------- 01 RF
NB01 = [
    md("""
# 01 · Train the Random Forest classifier (Tier 2)

**What:** a scikit-learn Random Forest that maps an actor's 12 Tier-1 features to one of five
classes — latency-critical, interactive, throughput, maintenance, system.

**Inputs:** stage-1 data from the private HF dataset repo — actor features with a class `label`,
time-based splits, `feature_spec.json` and `label_source.json`, which says where labels come from:
* `fiu_process_map` (the original design): FIU rows labelled by the team's process→class map;
  MSR behaviour-rule labels are then only a sanity check;
* `msr_behavior_rules` (MSR-only build): MSR actor-windows labelled by transparent threshold rules.
  The RF then learns the rules back, so high accuracy here is expected and is **not** evidence of
  learning — report it as such.

**Outputs:** `rf/model.skops` (skops, not pickle), `rf/config.json`, `rf/metrics.json`, figures —
pushed to the HF model repo under `rf/`.

**Where it fits:** first stage of training (RF → beta-VAE → MLP). After this notebook, run
`critiq hub pull-models` and `critiq labels priority` in `critiq-main` (Phase 7).
"""),
    code('''CONFIG = {
''' + COMMON_CONFIG + '''    "n_estimators_grid": [100, 150, 300],
    "max_depth_grid": [8, 12, 16],
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "rows_per_actor_per_day": 2000,
    "targets": {"macro_f1": 0.85, "latency_critical_recall": 0.90},
    "inference_actors": 500,
    "n_jobs": -1,              # CPU cores for training (-1 = all)
}'''),
    code(SETUP),
    code(HELPERS),
    md("## Load data"),
    code('''root = dataset_root(["actor_features/*", "splits.json", "feature_spec.json"])
spec = json.loads((root / "feature_spec.json").read_text())
assert spec["actor_features"] == list(fs.ACTOR_FEATURES), "feature order differs between data and critiq_models"

src_file = root / "label_source.json"
LABELS = json.loads(src_file.read_text()) if src_file.is_file() else {"label_source": "fiu_process_map",
                                                                        "train_dataset": "fiu"}
TRAIN_DS = LABELS["train_dataset"]
print("label source:", LABELS["label_source"], "| training dataset:", TRAIN_DS)
data = pd.concat([pd.read_parquet(p) for p in sorted((root / "actor_features" / TRAIN_DS).glob("*.parquet"))],
                 ignore_index=True)
n_all = len(data)
data = data[data["label"] >= 0].copy()
print(f"{TRAIN_DS} rows: {n_all:,} total, {len(data):,} with a class label")

# cap rows per actor per day (seeded) so a few busy actors do not dominate
data["day"] = data["t_end_us"] // 86_400_000_000
data = data.sample(frac=1.0, random_state=SEED)
data = data[data.groupby(["trace_name", "actor_key", "day"]).cumcount() < CONFIG["rows_per_actor_per_day"]]
data = data.sort_values(["trace_name", "cycle_idx", "actor_id"]).reset_index(drop=True)

X = data[list(fs.ACTOR_FEATURES)].to_numpy(np.float64)
y = data["label"].to_numpy(int)
split = data["split"].to_numpy()
hold = data["is_holdout"].to_numpy(bool) if "is_holdout" in data else np.zeros(len(data), bool)
tr, va, te = split == "train", split == "val", split == "test"
print(f"after cap: {len(data):,} rows | train {tr.sum():,} | val {va.sum():,} | test {te.sum():,} "
      f"(of which held-out actors/traces {int((te & hold).sum()):,})")
balance = pd.crosstab(pd.Series(y, name="class").map(dict(enumerate(fs.CLASSES))), pd.Series(split, name="split"))
display(balance) if IN_COLAB else print(balance)'''),
    md("## Train (grid search on the validation period)"),
    code('''from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

def make_rf(n, d):
    return RandomForestClassifier(n_estimators=n, max_depth=d, min_samples_leaf=CONFIG["min_samples_leaf"],
                                  max_features=CONFIG["max_features"], class_weight=CONFIG["class_weight"],
                                  random_state=SEED, n_jobs=CONFIG["n_jobs"])

grid = []
for n in CONFIG["n_estimators_grid"]:
    for d in CONFIG["max_depth_grid"]:
        t = time.time()
        rf = make_rf(n, d).fit(X[tr], y[tr])
        f1 = f1_score(y[va], rf.predict(X[va]), average="macro", labels=np.unique(y[va]))
        grid.append({"n_estimators": n, "max_depth": d, "val_macro_f1": f1, "fit_s": time.time() - t})
        print(f"n_estimators={n:3d} max_depth={d:2d}  val macro-F1={f1:.4f}")
grid_df = pd.DataFrame(grid)
best = grid_df.sort_values(["val_macro_f1", "n_estimators", "max_depth"], ascending=[False, True, True]).iloc[0]
print("best:", best.to_dict())
final = make_rf(int(best.n_estimators), int(best.max_depth)).fit(X[tr | va], y[tr | va])'''),
    md("## Evaluate on the held-out test period"),
    code('''from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

labels = list(range(len(fs.CLASSES)))
y_pred = final.predict(X[te])
present = np.unique(y[te])
report = classification_report(y[te], y_pred, labels=labels, target_names=list(fs.CLASSES),
                               zero_division=0, output_dict=True)
macro_f1 = f1_score(y[te], y_pred, average="macro", labels=present)
lc_recall = report["latency_critical"]["recall"] if 0 in present else float("nan")
print(pd.DataFrame(report).T.round(3))
print(f"test macro-F1 (classes present) = {macro_f1:.4f} | latency-critical recall = {lc_recall:.4f}")

cm = confusion_matrix(y[te], y_pred, labels=labels)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=list(fs.CLASSES)).plot(ax=ax, xticks_rotation=45, colorbar=False)
ax.set_title(f"RF confusion matrix ({TRAIN_DS} test period)")
save_fig(fig, "rf_confusion_matrix", "rf"); plt.show()

imp = pd.Series(final.feature_importances_, index=list(fs.ACTOR_FEATURES)).sort_values()
fig, ax = plt.subplots(figsize=(6, 4))
imp.plot.barh(ax=ax); ax.set_xlabel("mean decrease in impurity"); ax.set_title("RF feature importance")
save_fig(fig, "rf_feature_importance", "rf"); plt.show()

rng = np.random.default_rng(SEED)
sample = X[rng.choice(len(X), size=CONFIG["inference_actors"], replace=len(X) < CONFIG["inference_actors"])]
times = []
for _ in range(20):
    t = time.perf_counter(); final.predict_proba(sample); times.append((time.perf_counter() - t) * 1000)
infer_ms = float(np.median(times))
print(f"inference time for {CONFIG['inference_actors']} actors: {infer_ms:.1f} ms (median of 20)")

holdout_f1 = float("nan")
if (te & hold).any():
    holdout_f1 = float(f1_score(y[te & hold], final.predict(X[te & hold]), average="macro",
                                labels=np.unique(y[te & hold])))
    print(f"macro-F1 on held-out (never trained on) traces: {holdout_f1:.4f}")

msr_agreement = float("nan")
msr_dir = root / "actor_features" / "msr"
if TRAIN_DS != "msr" and msr_dir.is_dir() and any(msr_dir.glob("*.parquet")):
    msr = pd.concat([pd.read_parquet(p) for p in sorted(msr_dir.glob("*.parquet"))], ignore_index=True)
    msr = msr[(msr["split"] == "test") & (msr["rule_class"] >= 0)]
    if len(msr):
        msr_agreement = float((final.predict(msr[list(fs.ACTOR_FEATURES)].to_numpy()) == msr["rule_class"]).mean())
print(f"MSR sanity (agreement with behaviour rules, test period): {msr_agreement:.3f}")'''),
    md("## Quality gate"),
    code('''failed = quality_gate([
    ("macro_f1", macro_f1, CONFIG["targets"]["macro_f1"], True),
    ("latency_critical_recall", lc_recall if lc_recall == lc_recall else 0.0,
     CONFIG["targets"]["latency_critical_recall"], True),
])'''),
    md("## Export"),
    code('''import sklearn
rf_dir = OUT / "rf"
mio.save_rf(final, rf_dir, {
    "feature_order": list(fs.ACTOR_FEATURES), "classes": list(range(len(fs.CLASSES))),
    "class_names": list(fs.CLASSES), "params": final.get_params(), "seed": SEED,
    "sklearn_version": sklearn.__version__, "spec_version": fs.SPEC_VERSION,
    "n_train_rows": int((tr | va).sum()),
})
metrics = {
    "macro_f1": macro_f1, "latency_critical_recall": lc_recall,
    "per_class": {c: report[c] for c in fs.CLASSES}, "confusion_matrix": cm.tolist(),
    "feature_importance": imp.sort_values(ascending=False).to_dict(), "inference_ms_500_actors": infer_ms,
    "msr_rule_agreement": msr_agreement, "macro_f1_holdout_traces": holdout_f1,
    "label_source": LABELS["label_source"], "train_dataset": TRAIN_DS,
    "grid": grid, "best_params": best.to_dict(),
    "targets": CONFIG["targets"], "targets_missed": failed,
    "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
}
mio.save_json(metrics, rf_dir / "metrics.json")
grid_df.to_csv(rf_dir / "grid_search.csv", index=False)
print(sorted(p.name for p in rf_dir.iterdir()))'''),
    md("## Push to the Hugging Face model repo"),
    code('''commit = push_component(rf_dir, "rf", f"RF: macro-F1 {macro_f1:.3f}, LC recall {lc_recall:.3f}, "
                                      f"n={int(best.n_estimators)} depth={int(best.max_depth)}")
update_model_card()'''),
    md("""
## Summary

Pushed `rf/` (model, config, metrics, figures) and refreshed the model card.
**Next:** in `critiq-main` run `critiq hub pull-models`, `critiq labels priority`,
`critiq hub push-data --stage 2`, then open notebook 02.
"""),
    code('''print(json.dumps({"component": "rf", "commit": commit, "macro_f1": round(macro_f1, 4),
                  "latency_critical_recall": round(lc_recall, 4), "targets_missed": failed}, indent=2))'''),
]

# --------------------------------------------------------------- 02 VAE
NB02 = [
    md("""
# 02 · Train the beta-VAE fingerprinter (Tier 3)

**What:** a beta-VAE over the 60 system statistics (which include the RF class mix) producing a
32-dim fingerprint, a reconstruction error, a Mahalanobis distance to 8 k-means clusters, and a
predicted next-cycle P99 (auxiliary head).

**Inputs:** stage-2 data — `system_stats` for the training datasets (train/val/test) and the
hold-out data (Alibaba and/or MSR servers never seen in training, flagged `is_holdout`),
with `aux_target = log1p(next-cycle P99 ms)`. Runs **after notebook 01**: the notebook stops if the
data was built with a different RF than the one on the model repo.

**Outputs:** `vae/` (model.safetensors, config, scaler, kmeans, ood_thresholds, metrics) and the
ablation variant `vae_plain/` (beta = 0, no auxiliary loss).
"""),
    code('''CONFIG = {
''' + COMMON_CONFIG + '''    "beta_max": 0.5,
    "beta_warmup_epochs": 20,
    "aux_lambda": 1.0,
    "lr": 1e-3,
    "batch_size": 256,
    "max_epochs": 100,
    "patience": 10,
    "kmeans_k": 8,
    "ood_percentile": 99,
    "active_unit_kl": 0.01,
    "train_plain_variant": True,
    "tsne_sample": 3000,
    "targets": {"active_units": 16, "aux_r2": 0.5, "silhouette": 0.3},
}'''),
    code(SETUP),
    code(HELPERS),
    md("## Load data and check the RF revision"),
    code('''root = dataset_root(["system_stats/*", "stage2.json", "feature_spec.json"])
rf_revision = json.loads((root / "stage2.json").read_text())["rf_revision"]
check_rf_revision(rf_revision)

files = sorted((root / "system_stats").glob("*/*.parquet"))
sysdf = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
assert list(sysdf.columns[sysdf.columns.isin(fs.SYSTEM_STATS)]) == list(fs.SYSTEM_STATS)
sysdf = sysdf[sysdf["window_full"]].reset_index(drop=True)
S = sysdf[list(fs.SYSTEM_STATS)].to_numpy(np.float64)
aux = sysdf["aux_target"].to_numpy(np.float64)
is_hold = ((sysdf["dataset"] == "alibaba") | sysdf.get("is_holdout", False)).to_numpy(bool)
split = sysdf["split"].to_numpy()
tr, va, te = (~is_hold) & (split == "train"), (~is_hold) & (split == "val"), (~is_hold) & (split == "test")
print(f"rows: train {tr.sum():,} | val {va.sum():,} | test {te.sum():,} | hold-out {is_hold.sum():,}")

mean = S[tr].mean(axis=0)
std = S[tr].std(axis=0)
std[std == 0] = 1.0
Z = (S - mean) / std'''),
    md("## Train (beta warm-up, early stopping on validation loss)"),
    code('''import torch
from critiq_models.architectures import BetaVAE, kl_per_dim, seed_everything, vae_loss

def batches(n, bs, gen):
    idx = torch.randperm(n, generator=gen)
    for i in range(0, n, bs):
        yield idx[i:i + bs]

def epoch_loss(model, X, Y, beta, lam, train, opt=None, gen=None):
    model.train(train)
    tot, n = 0.0, 0
    order = batches(len(X), CONFIG["batch_size"], gen) if train else [torch.arange(len(X))]
    for b in order:
        x, yb = X[b], Y[b]
        recon, mu, logvar, pred = model(x)
        m = torch.isfinite(yb)
        l = lam if bool(m.any()) else 0.0
        loss, _ = vae_loss(recon, x, mu, logvar, pred[m], yb[m], beta, l)
        if train:
            opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss) * len(b); n += len(b)
    return tot / max(n, 1)

def train_vae(beta_max, lam, tag):
    seed_everything(SEED)
    gen = torch.Generator().manual_seed(SEED)
    Xtr, Xva = torch.tensor(Z[tr], dtype=torch.float32), torch.tensor(Z[va], dtype=torch.float32)
    Ytr, Yva = torch.tensor(aux[tr], dtype=torch.float32), torch.tensor(aux[va], dtype=torch.float32)
    model = BetaVAE()
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    best, best_state, wait, hist = float("inf"), None, 0, []
    warm = CONFIG["beta_warmup_epochs"]
    for ep in range(CONFIG["max_epochs"]):
        beta = beta_max * min(1.0, ep / warm) if warm else beta_max
        trl = epoch_loss(model, Xtr, Ytr, beta, lam, True, opt, gen)
        with torch.no_grad():
            val = epoch_loss(model, Xva, Yva, beta, lam, False)
        hist.append({"epoch": ep, "beta": beta, "train_loss": trl, "val_loss": val})
        if ep % 10 == 0 or ep == CONFIG["max_epochs"] - 1:
            print(f"[{tag}] epoch {ep:3d} beta={beta:.3f} train={trl:.4f} val={val:.4f}")
        if ep + 1 < warm:
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            continue
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= CONFIG["patience"]:
                print(f"[{tag}] early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist)'''),
    md("## Clusters, OOD thresholds and quality metrics"),
    code('''from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.manifold import TSNE
from sklearn.metrics import r2_score, silhouette_score

def infer(model, rows):
    with torch.no_grad():
        o = model.infer(torch.tensor(Z[rows], dtype=torch.float32))
    return {k: v.numpy().astype(np.float64) for k, v in o.items()}

def post_process(model, tag, beta_max, lam, hist):
    o_tr, o_va, o_te, o_ho = infer(model, tr), infer(model, va), infer(model, te), infer(model, is_hold)
    k = CONFIG["kmeans_k"]
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(o_tr["mu"])
    covs = []
    for c in range(k):
        pts = o_tr["mu"][km.labels_ == c]
        covs.append(LedoitWolf().fit(pts).covariance_ if len(pts) > 2 else np.eye(fs.FINGERPRINT_DIM))
    covs = np.stack(covs)
    maha = lambda o: mio.mahalanobis_to_clusters(o["mu"], km.cluster_centers_, covs)[0]
    thr = {"recon_error": float(np.percentile(o_va["recon_error"], CONFIG["ood_percentile"])),
           "mahalanobis": float(np.percentile(maha(o_va), CONFIG["ood_percentile"]))}
    with torch.no_grad():
        kl = kl_per_dim(torch.tensor(o_va["mu"]), torch.tensor(o_va["logvar"])).numpy()
    active = int((kl > CONFIG["active_unit_kl"]).sum())
    fin = np.isfinite(aux[te])
    aux_r2 = float(r2_score(aux[te][fin], o_te["pred_p99_log"][fin])) if lam > 0 and fin.sum() > 1 else float("nan")
    rng = np.random.default_rng(SEED)
    sil_idx = rng.choice(len(o_tr["mu"]), size=min(5000, len(o_tr["mu"])), replace=False)
    sil = float(silhouette_score(o_tr["mu"][sil_idx], km.labels_[sil_idx])) if k > 1 else float("nan")

    def flagged(o):
        return float(((o["recon_error"] > thr["recon_error"]) | (maha(o) > thr["mahalanobis"])).mean()) if len(o["mu"]) else float("nan")

    metrics = {"variant": tag, "beta_max": beta_max, "aux_lambda": lam, "epochs": int(len(hist)),
               "active_units": active, "kl_per_dim": kl.tolist(), "aux_r2_test": aux_r2, "silhouette": sil,
               "ood_thresholds": thr, "ood_flag_rate_test": flagged(o_te), "ood_flag_rate_holdout": flagged(o_ho),
               "rf_revision": rf_revision, "rows": {"train": int(tr.sum()), "val": int(va.sum()),
                                                    "test": int(te.sum()), "holdout": int(is_hold.sum())}}

    n = min(CONFIG["tsne_sample"], len(o_te["mu"]))
    if n >= 10:
        idx = rng.choice(len(o_te["mu"]), size=n, replace=False)
        emb = TSNE(n_components=2, random_state=SEED, perplexity=min(30, n - 1), init="pca").fit_transform(o_te["mu"][idx])
        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=km.predict(o_te["mu"][idx]), s=4, cmap="tab10")
        ax.set_title(f"{tag}: t-SNE of test fingerprints (colour = cluster)")
        save_fig(fig, f"{tag}_tsne", tag); plt.show()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, vals in ((axes[0], "recon_error", lambda o: o["recon_error"]), (axes[1], "mahalanobis", maha)):
        ax.hist(vals(o_te), bins=50, alpha=0.6, density=True, label="test period")
        if len(o_ho["mu"]):
            ax.hist(vals(o_ho), bins=50, alpha=0.6, density=True, label="hold-out (unseen)")
        ax.axvline(thr[key], color="k", ls="--", label="99th pct (val)")
        ax.set_title(key); ax.legend()
    save_fig(fig, f"{tag}_ood_scores", tag); plt.show()
    return km, covs, thr, metrics

variants = [("vae", CONFIG["beta_max"], CONFIG["aux_lambda"])]
if CONFIG["train_plain_variant"]:
    variants.append(("vae_plain", 0.0, 0.0))
results = {}
for tag, beta_max, lam in variants:
    model, hist = train_vae(beta_max, lam, tag)
    km, covs, thr, metrics = post_process(model, tag, beta_max, lam, hist)
    results[tag] = (model, hist, km, covs, thr, metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "kl_per_dim"}, indent=2))'''),
    md("## Quality gate (main variant)"),
    code('''m = results["vae"][5]
failed = quality_gate([
    ("active_units", m["active_units"], CONFIG["targets"]["active_units"], True),
    ("aux_r2_test", m["aux_r2_test"] if m["aux_r2_test"] == m["aux_r2_test"] else -1.0, CONFIG["targets"]["aux_r2"], True),
    ("silhouette", m["silhouette"] if m["silhouette"] == m["silhouette"] else -1.0, CONFIG["targets"]["silhouette"], True),
])
m["targets"], m["targets_missed"] = CONFIG["targets"], failed'''),
    md("## Export"),
    code('''for tag, (model, hist, km, covs, thr, metrics) in results.items():
    d = OUT / tag
    mio.save_torch(model, d, {"input_dim": len(fs.SYSTEM_STATS), "latent_dim": fs.FINGERPRINT_DIM,
                              "beta_max": metrics["beta_max"], "aux_lambda": metrics["aux_lambda"],
                              "epochs_trained": metrics["epochs"], "seed": SEED, "rf_revision": rf_revision,
                              "spec_version": fs.SPEC_VERSION, "aux_target": "log1p(next-cycle P99 ms)"})
    mio.save_scaler(mean, std, d / "scaler.json")
    mio.save_kmeans(km.cluster_centers_, covs, d / "kmeans.json")
    mio.save_json(thr, d / "ood_thresholds.json")
    mio.save_json(metrics, d / "metrics.json")
    hist.to_csv(d / "training_history.csv", index=False)
    print(tag, sorted(p.name for p in d.iterdir()))'''),
    md("## Push to the Hugging Face model repo"),
    code('''commits = {}
for tag, (_, _, _, _, _, metrics) in results.items():
    commits[tag] = push_component(OUT / tag, tag,
        f"{tag}: active units {metrics['active_units']}, aux R2 {metrics['aux_r2_test']:.3f}, "
        f"silhouette {metrics['silhouette']:.3f} (RF {rf_revision[:10]})")
update_model_card()'''),
    md("""
## Summary

Pushed `vae/` and (if enabled) `vae_plain/` with scaler, clusters, OOD thresholds and metrics.
**Next:** open notebook 03 (policy MLP).
"""),
    code('''print(json.dumps({"commits": commits, "targets_missed": results["vae"][5]["targets_missed"]}, indent=2))'''),
]

# --------------------------------------------------------------- 03 MLP
NB03 = [
    md("""
# 03 · Train the policy MLP (Tier 5)

**What:** an MLP (38 → 64 → 32 → 4) choosing a priority P0–P3 for an actor from the cycle's
32-dim fingerprint, the actor's RF class (one-hot) and RF confidence.

**Inputs:** stage-2 priority labels (counterfactual BFQ simulation, train/val periods only — the
test period is reserved for the end-to-end experiments). Fingerprints are computed here with
the `vae/` model from the model repo, so runs **after notebook 02**.

**Outputs:** `mlp/model.safetensors`, `mlp/config.json`, `mlp/metrics.json`, figures.
"""),
    code('''CONFIG = {
''' + COMMON_CONFIG + '''    "lr": 1e-3,
    "batch_size": 256,
    "max_epochs": 50,
    "patience": 8,
    "class_weight_ratio": 1.5,   # use class weights if max/min label count exceeds this
}'''),
    code(SETUP),
    code(HELPERS),
    md("## Load labels and the VAE, compute fingerprints"),
    code('''import torch
from critiq_models.architectures import PolicyMLP, seed_everything

root = dataset_root(["priority_labels/*", "stage2.json"])
labels = pd.read_parquet(root / "priority_labels" / "priority_labels.parquet")
rf_revision = json.loads((root / "stage2.json").read_text())["rf_revision"]
check_rf_revision(rf_revision)
labels = labels[labels["rf_class"] >= 0].reset_index(drop=True)
print(f"labels: {len(labels):,} | tie rate {labels['tie'].mean():.3f}")
print(labels.groupby("split")["label"].value_counts().unstack(fill_value=0))

vroot = models_root(["vae/*"])
vae, vcfg = mio.load_torch("vae", vroot / "vae")
vmean, vstd = mio.load_scaler(vroot / "vae" / "scaler.json")
S = (labels[list(fs.SYSTEM_STATS)].to_numpy(np.float64) - vmean) / vstd
with torch.no_grad():
    MU = vae.infer(torch.tensor(S, dtype=torch.float32))["mu"].numpy()
Xp = np.asarray([fs.policy_input(mu, c, p) for mu, c, p in
                 zip(MU, labels["rf_class"].to_numpy(), labels["rf_confidence"].to_numpy())], dtype=np.float32)
yp = labels["label"].to_numpy(np.int64)
tr, va = (labels["split"] == "train").to_numpy(), (labels["split"] == "val").to_numpy()
print("policy input:", Xp.shape, "| train", tr.sum(), "| val", va.sum())'''),
    md("## Train"),
    code('''seed_everything(SEED)
counts = np.bincount(yp[tr], minlength=4).astype(float)
nz = counts[counts > 0]
use_w = len(nz) > 1 and nz.max() / nz.min() > CONFIG["class_weight_ratio"]
weights = np.where(counts > 0, counts.sum() / (4 * np.maximum(counts, 1)), 0.0) if use_w else np.ones(4)
print("label counts (train):", counts.tolist(), "| class weights:", np.round(weights, 3).tolist())
loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
model = PolicyMLP()
opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
gen = torch.Generator().manual_seed(SEED)
Xtr, Ytr = torch.tensor(Xp[tr]), torch.tensor(yp[tr])
Xva, Yva = torch.tensor(Xp[va]), torch.tensor(yp[va])
best, best_state, wait, hist = float("inf"), None, 0, []
for ep in range(CONFIG["max_epochs"]):
    model.train()
    for b in torch.randperm(len(Xtr), generator=gen).split(CONFIG["batch_size"]):
        opt.zero_grad(); loss = loss_fn(model(Xtr[b]), Ytr[b]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        trl, val = float(loss_fn(model(Xtr), Ytr)), float(loss_fn(model(Xva), Yva)) if len(Xva) else float("nan")
    hist.append({"epoch": ep, "train_loss": trl, "val_loss": val})
    print(f"epoch {ep:2d} train={trl:.4f} val={val:.4f}")
    crit = val if val == val else trl
    if crit < best - 1e-6:
        best, wait, best_state = crit, 0, {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= CONFIG["patience"]:
            print("early stop"); break
model.load_state_dict(best_state); model.eval()'''),
    md("## Evaluate (validation period)"),
    code('''from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score

ev = va if va.any() else tr
with torch.no_grad():
    pred = model(torch.tensor(Xp[ev])).argmax(-1).numpy()
acc = float(accuracy_score(yp[ev], pred))
mf1 = float(f1_score(yp[ev], pred, average="macro", labels=np.unique(yp[ev])))
cm = confusion_matrix(yp[ev], pred, labels=[0, 1, 2, 3])
per_class = {fs.CLASSES[int(c)]: float((pred[g] == yp[ev][g]).mean())
             for c in np.unique(labels["rf_class"][ev]) for g in [(labels["rf_class"][ev] == c).to_numpy()]}
print(f"accuracy {acc:.4f} | macro-F1 {mf1:.4f}")
print("accuracy per actor class:", json.dumps(per_class, indent=2))
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=list(fs.PRIORITIES)).plot(ax=ax, colorbar=False)
ax.set_title("Policy MLP confusion matrix (validation)")
save_fig(fig, "mlp_confusion_matrix", "mlp"); plt.show()
failed = []  # the spec sets no numeric target for the MLP; metrics are reported as-is'''),
    md("## Export"),
    code('''d = OUT / "mlp"
mio.save_torch(model, d, {"input_dim": len(fs.POLICY_FEATURES), "n_out": 4, "seed": SEED,
                          "policy_features": list(fs.POLICY_FEATURES), "class_weights": weights.tolist(),
                          "rf_revision": rf_revision, "vae_config": vcfg, "spec_version": fs.SPEC_VERSION})
metrics = {"accuracy": acc, "macro_f1": mf1, "confusion_matrix": cm.tolist(),
           "accuracy_per_actor_class": per_class, "eval_split": "val" if va.any() else "train",
           "epochs": len(hist), "rows": {"train": int(tr.sum()), "val": int(va.sum())},
           "label_distribution_train": (counts / max(counts.sum(), 1)).tolist(), "rf_revision": rf_revision}
mio.save_json(metrics, d / "metrics.json")
pd.DataFrame(hist).to_csv(d / "training_history.csv", index=False)
print(sorted(p.name for p in d.iterdir()))'''),
    md("## Push to the Hugging Face model repo"),
    code('''commit = push_component(d, "mlp", f"MLP: accuracy {acc:.3f}, macro-F1 {mf1:.3f} (RF {rf_revision[:10]})")
update_model_card()'''),
    md("""
## Summary

Pushed `mlp/`. **Next:** notebook 04 deploys the Space; then in `critiq-main` run
`critiq hub pull-models` and pin `huggingface.model_revision` for final experiments.
"""),
    code('''print(json.dumps({"component": "mlp", "commit": commit, "accuracy": round(acc, 4), "macro_f1": round(mf1, 4)}, indent=2))'''),
]

# ------------------------------------------------------------ 04 Deploy
NB04 = [
    md("""
# 04 · Deploy the Hugging Face Space (REST API)

**What:** builds `hf_space/` with a copy of `critiq_models/` (so serving uses the exact training
code), creates/updates the Docker Space, sets `MODEL_REPO` / `MODEL_REVISION` (and the
`HF_TOKEN` secret when the model repo is private), uploads, waits until it is running, then calls
`/health` and a sample `/v1/infer_cycle` and prints the response and latency.

Run after notebooks 01–03 have pushed `rf/`, `vae/` and `mlp/`.
"""),
    code('''CONFIG = {
''' + COMMON_CONFIG + '''    "space_id": "spinaprinceps/critiq-v2-api",
    "private_space": False,
    "model_revision": "main",      # pin a commit hash for final experiments
    "hardware": None,              # None = free CPU tier
    "poll_timeout_s": 1800,
}'''),
    code(SETUP),
    code(HELPERS),
    md("## Build the Space folder"),
    code('''import re, shutil
src = PROJECT / "critiq-colab" / "hf_space"
build = Path(CONFIG.get("output_dir") or ".") / "space_build"
shutil.rmtree(build, ignore_errors=True)
shutil.copytree(src, build, ignore=shutil.ignore_patterns("__pycache__", "critiq_models"))
shutil.copytree(PROJECT / "critiq-colab" / "critiq_models", build / "app" / "critiq_models",
                ignore=shutil.ignore_patterns("__pycache__"))
req = (build / "requirements.txt").read_text()
pinned_sklearn = re.search(r"scikit-learn==([\\w.]+)", req).group(1)
try:
    rf_cfg = json.loads((models_root(["rf/config.json"]) / "rf" / "config.json").read_text())
    if rf_cfg.get("sklearn_version") != pinned_sklearn:
        warnings.warn(f"RF trained with scikit-learn {rf_cfg.get('sklearn_version')} but the Space pins "
                      f"{pinned_sklearn}; skops loading may fail - align requirements.txt")
    else:
        print(f"scikit-learn version matches ({pinned_sklearn})")
except Exception as e:
    print("could not check RF scikit-learn version:", e)
print(sorted(str(p.relative_to(build)) for p in build.rglob("*") if p.is_file()))'''),
    md("## Create / update the Space and wait until it runs"),
    code('''space_url = None
if CONFIG["dry_run"]:
    print("dry run: Space folder built, nothing uploaded")
else:
    sid = CONFIG["space_id"]
    api.create_repo(sid, repo_type="space", space_sdk="docker", private=CONFIG["private_space"], exist_ok=True)
    api.add_space_variable(sid, "MODEL_REPO", CONFIG["model_repo"])
    api.add_space_variable(sid, "MODEL_REVISION", CONFIG["model_revision"])
    if CONFIG["private_models"]:
        api.add_space_secret(sid, "HF_TOKEN", HF_TOKEN)
    api.add_space_variable(sid, "PRIVATE_SPACE", "1" if CONFIG["private_space"] else "0")
    if CONFIG["hardware"]:
        api.request_space_hardware(sid, CONFIG["hardware"])
    info = api.upload_folder(folder_path=str(build), repo_id=sid, repo_type="space",
                             commit_message=f"deploy CritiQ API (models {CONFIG['model_repo']}@{CONFIG['model_revision']})")
    print("uploaded:", info.oid)
    t0 = time.time()
    while True:
        stage = api.get_space_runtime(sid).stage
        print(f"{time.time() - t0:6.0f}s  {stage}")
        if stage == "RUNNING":
            break
        if stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
            raise RuntimeError(f"Space failed: {stage} - open the Space logs on huggingface.co")
        if time.time() - t0 > CONFIG["poll_timeout_s"]:
            raise TimeoutError("Space did not start in time")
        time.sleep(20)
    host = getattr(api.space_info(sid), "host", None)
    space_url = host or "https://" + sid.replace("/", "-").replace("_", "-").replace(".", "-").lower() + ".hf.space"
    print("Space URL:", space_url)'''),
    md("## Smoke test: /health and a sample /v1/infer_cycle"),
    code('''import requests
if space_url:
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if CONFIG["private_space"] and HF_TOKEN else {}
    h = requests.get(space_url + "/health", headers=headers, timeout=60)
    print("health:", h.status_code, h.json())
    root = dataset_root(["system_stats/*", "actor_features/*"])
    s_row = pd.read_parquet(sorted((root / "system_stats").glob("*/*.parquet"))[0]).iloc[-1]
    a_rows = pd.read_parquet(sorted((root / "actor_features").glob("*/*.parquet"))[0]).head(5)
    payload = {"cycle_idx": int(s_row["cycle_idx"]), "system_stats": [float(s_row[c]) for c in fs.SYSTEM_STATS],
               "actors": [{"actor_id": int(r.actor_id), "features": [float(r[c]) for c in fs.ACTOR_FEATURES]}
                          for _, r in a_rows.iterrows()]}
    t = time.perf_counter()
    r = requests.post(space_url + "/v1/infer_cycle", json=payload, headers=headers, timeout=60)
    print(f"infer_cycle: HTTP {r.status_code} in {(time.perf_counter() - t) * 1000:.0f} ms")
    print(json.dumps(r.json(), indent=2)[:3000])
else:
    print("skipped (dry run)")'''),
    md("""
## Summary

The Space serves the models from `MODEL_REPO@MODEL_REVISION`. Put its URL into
`critiq-main/configs/default.yaml` (`huggingface.space_url`) and `critiq-main/HUGGINGFACE.md`.
"""),
    code('''print(json.dumps({"space_id": CONFIG["space_id"], "space_url": space_url,
                  "model_repo": CONFIG["model_repo"], "model_revision": CONFIG["model_revision"]}, indent=2))'''),
]


def write(name: str, cells: list) -> Path:
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "toc_visible": True},
    })
    nbformat.validate(nb)
    NB_DIR.mkdir(parents=True, exist_ok=True)
    path = NB_DIR / name
    nbformat.write(nb, str(path))
    return path


def main() -> None:
    for name, cells in (("01_train_random_forest.ipynb", NB01), ("02_train_beta_vae.ipynb", NB02),
                        ("03_train_policy_mlp.ipynb", NB03), ("04_deploy_hf_space.ipynb", NB04)):
        print("wrote", write(name, cells))


if __name__ == "__main__":
    main()
