"""Walkthrough sections 4–8: one real 500 ms cycle through the seven tiers, input → output."""

from __future__ import annotations

from typing import Any

import numpy as np

from critiq.demo import charts
from critiq.demo.context import Ctx
from critiq.inference.contract import ACTOR_FEATURES, CLASSES, SYSTEM_STATS, policy_input
from critiq.inference.contract import feature_spec as fs

PRIORITY_CLASS = {0: "real-time", 1: "best-effort", 2: "best-effort", 3: "idle"}
JUMP_STEPS = ("64 KB", "1 MB", "16 MB", "256 MB", "4 GB")
GAP_NAMES = ("first request", "<0.1 ms", "<1 ms", "<10 ms", "<100 ms", "<1 s", "<10 s", ">=10 s")
FEATURE_HEAD = ("read%", "log2 sz", "size cv", "seq", "gap us", "gap cv", "req/s", "MB/s", "small wr", "spread",
                "queue", "t.o.d")
MODE_STYLE = {"FULL": "green", "CLASS_ONLY": "yellow", "BYPASS": "red"}
GUARD_RULES = (
    ("no model available", "BYPASS", ("no model available",)),
    ("cold start: fewer than {cold} requests seen", "CLASS_ONLY", ("cold start",)),
    ("change detected (sudden shift in rate, size or read share)", "CLASS_ONLY",
     ("change detected", "post-change hold")),
    ("all active workloads share one class for {cycles} cycles (alone: BYPASS)", "CLASS_ONLY / BYPASS",
     ("homogeneous workload", "single actor")),
    ("models unreachable, classifier still answers", "CLASS_ONLY", ("inference unavailable",)),
    ("fingerprint not ready (largest window not full)", "CLASS_ONLY", ("fingerprint",)),
    ("unfamiliar situation (out-of-distribution)", "CLASS_ONLY / BYPASS", ("out-of-distribution",)),
    ("no policy output", "CLASS_ONLY", ("no policy output",)),
    ("otherwise: everything looks normal", "FULL", ("in distribution",)),
)


def cls_name(c: int) -> str:
    return CLASSES[int(c)].replace("_", "-") if 0 <= int(c) < len(CLASSES) else "none yet"


def prio_name(p: int) -> str:
    return f"P{int(p)} ({PRIORITY_CLASS[int(p)]})"


def token_words(row: Any) -> list[str]:
    """The four token ids of one request, in words."""
    op, size, jump, gap = (int(v) for v in row)
    if op >= fs.TOKEN_VOCAB[0]:
        return ["(pad)"] * 4
    lo = 2 ** (size + fs.SIZE_LOG2_MIN)
    size_txt = ">=1 MB" if size >= fs.TOKEN_VOCAB[1] - 1 else (f"{lo // 1024} KB+" if lo >= 1024 else f"{lo} B+")
    if jump == 0:
        jump_txt = "first"
    elif jump == 1:
        jump_txt = "sequential"
    else:
        k = (jump - 2) % (len(JUMP_STEPS) + 1)
        jump_txt = ("fwd " if jump - 2 <= len(JUMP_STEPS) else "back ") + (
            f"<={JUMP_STEPS[k]}" if k < len(JUMP_STEPS) else f">{JUMP_STEPS[-1]}")
    return ["write" if op else "read", size_txt, jump_txt, GAP_NAMES[gap]]


def _shape(name: str, arr: Any) -> str:
    a = np.asarray(arr)
    return f"{name}: {a.dtype} [{', '.join(str(s) for s in a.shape)}]"


def _need_cycle(ctx: Ctx) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The captured window and its example cycle, or a notice when there is none."""
    snap = ctx.snapshot()
    if snap is None or snap.get("cycle") is None:
        ctx.ui.note("no captured cycle to show: run `python -m critiq.cli demo` once without --no-live "
                    f"(it saves the window to {ctx.cache_dir})")
        return None
    return snap, snap["cycle"]


def _where(ctx: Ctx, snap: dict[str, Any], c: dict[str, Any]) -> None:
    row = c["row"]
    ctx.ui.print(f" [dim]{'live' if ctx.live else 'saved'} window: {snap['device']}, {snap['duration_s'] / 60:.0f} min "
                 f"from hour {snap['t0_s'] / 3600:.1f} of the week (test period, among its busiest 10%), "
                 f"{snap['n_requests']:,} requests[/]")
    ctx.ui.print(f" [dim]cycle shown: {row['cycle_idx']} of {len(snap['modes']):,} "
                 f"({row['t_end_us'] / 1e6:.1f} s into the window)[/]")


# ------------------------------------------------------------ 4 observer
def observer(ctx: Ctx) -> None:
    ui, cfg = ctx.ui, ctx.cfg
    w = float(cfg.features.actor_window_s)
    ui.io("Measures what every workload is doing right now. No model: only counting.",
          f"the request stream of the device (STEP 2), last {w:g} s  {ui.sym('dot')}  queue state from the simulator",
          [f"per workload with >= {cfg.features.min_requests_per_actor} requests in the window: 12 statistics, and "
           f"its last {fs.SEQ_LEN} requests as tokens;",
           "for the whole disk: 20 statistics over each of the last "
           f"{', '.join(str(x) for x in cfg.features.system_windows)} requests"],
          f"features [n, 12]  {ui.sym('dot')}  tokens [n, {fs.SEQ_LEN}, 4] {ui.sym('to')} Tier 2  {ui.sym('dot')}  "
          f"system statistics [60] {ui.sym('to')} Tier 3")
    got = _need_cycle(ctx)
    if got is None:
        return
    snap, c = got
    keys = snap["keys"]
    _where(ctx, snap, c)

    head = c["window_head"]
    ui.sub(f"RAW INPUT: the {c['window_n']:,} requests of the last {w:g} s (first {len(head)} shown; "
           f"table shape [{c['window_n']}, 5])")
    ui.table(["time (us)", "workload", "op", "offset (bytes)", "size (bytes)"],
             [[f"{int(r.ts_us):,}", str(r.workload), "read" if r.op == 0 else "write", f"{int(r.offset_bytes):,}",
               f"{int(r.size_bytes):,}"] for r in head.itertuples(index=False)], left=3)
    ui.print("   requests per workload in the window: " + ",  ".join(
        f"{k} {v}" for k, v in c["window_per_workload"].items())
        + f"   {ui.sym('to')}  {len(c['actor_ids'])} active (>= {cfg.features.min_requests_per_actor} requests)")

    feats = c["features"]
    ui.sub(f"OUTPUT (a)  {_shape('features', feats)}   one row per active workload")
    rows = []
    for i, a in enumerate(c["actor_ids"]):
        f = feats[i]
        rows.append([keys[a], f"{100 * f[0]:.0f}", f"{f[1]:.1f}", f"{f[2]:.2f}", f"{f[3]:.2f}", f"{f[4]:,.0f}",
                     f"{f[5]:.2f}", f"{f[6]:.0f}", f"{f[7]:.2f}", f"{f[8]:.2f}", f"{f[9]:.3f}", f"{f[10]:.0f}",
                     f"{f[11]:.2f}"])
    ui.table(["workload", *FEATURE_HEAD], rows)
    ui.para("columns = " + ", ".join(ACTOR_FEATURES), style="dim")

    ui.sub("Where training labels come from: the threshold rule each workload matches in this window")
    ui.table(["workload", "rule that fired", "label"],
             [[keys[a], c["rule_name"][i] or "no rule matched", cls_name(c["rule_class"][i]) if c["rule_class"][i] >= 0
               else "[yellow]no label[/]"] for i, a in enumerate(c["actor_ids"])], left=3)

    tokens, det = c["tokens"], c["token_detail"]
    if tokens is None or det is None:
        ui.note("the classifier in use reads the 12 features (Random Forest), so no request tokens are built")
    else:
        t = det["table"]
        ui.sub(f"OUTPUT (b)  {_shape('tokens', tokens)}   the last {len(t)} requests of {keys[det['actor_id']]}: "
               f"raw values {ui.sym('to')} token ids [op, size, jump, gap]")
        cells = [["(pad)", "", "", "", "[dim][" + ",".join(str(v) for v in fs.TOKEN_PAD) + "][/]"]] * det["pad"]
        for r in t.itertuples(index=False):
            jump = "first" if not r.has_prev else ("seq" if r.jump_bytes == 0 else f"{r.jump_bytes / 1e6:+,.1f}")
            gap = "-" if not r.has_prev else (f"{r.gap_us / 1000:.2f}" if r.gap_us < 1e6 else f"{r.gap_us / 1e6:.1f} s")
            cells.append(["write" if r.op else "read", f"{r.size_bytes / 1024:,.1f}", jump, gap,
                          f"[cyan][{r.tok_op},{r.tok_size},{r.tok_jump},{r.tok_gap}][/]"])
        half = (len(cells) + 1) // 2
        rows = []
        for i in range(half):
            left = [str(i + 1), *cells[i]]
            right = [str(half + i + 1), *cells[half + i]] if half + i < len(cells) else [""] * 6
            rows.append(left + ["|"] + right)
        hdr = ["#", "op", "size KB", "jump MB", "gap ms", "tokens"]
        ui.table(hdr + [" "] + hdr, rows, left=13)
        ui.print("   jump = distance from where the workload's previous request ended (seq = starts exactly there); "
                 "gap = time since it", style="dim")
        ui.print(f"   padding rows: {det['pad']} {ui.sym('dot')} vocabulary \\[op, size, jump, gap] = "
                 f"{list(fs.TOKEN_VOCAB)} {ui.sym('dot')} identical to what the pipeline fed the model: "
                 + (f"[green]{ui.sym('ok')}[/]" if det["matches_pipeline"] else f"[red]{ui.sym('bad')}[/]"))

    stats = c["stats"]
    per = len(SYSTEM_STATS) // len(fs.SYSTEM_WINDOWS)
    ui.sub(f"OUTPUT (c)  {_shape('system_stats', stats)}   {per} statistics x the last "
           f"{' / '.join(str(x) for x in fs.SYSTEM_WINDOWS)} requests of the whole disk")
    names = [n.split("_", 1)[1] for n in SYSTEM_STATS[:per]]
    half = (per + 1) // 2
    rows = []
    for i in range(half):
        row = [names[i], *[f"{stats[k * per + i]:.3f}" for k in range(len(fs.SYSTEM_WINDOWS))], "|"]
        j = half + i
        row += [names[j], *[f"{stats[k * per + j]:.3f}" for k in range(len(fs.SYSTEM_WINDOWS))]] if j < per \
            else [""] * (1 + len(fs.SYSTEM_WINDOWS))
        rows.append(row)
    hdr = ["statistic", *[f"last {x}" for x in fs.SYSTEM_WINDOWS]]
    ui.table(hdr + [" "] + hdr, rows, left=1)
    ui.print("   class_mix_0..4 = share of recent requests whose workload held each class (from Tier 2, "
             "earlier cycles)", style="dim")
    ui.next("the tokens go to Tier 2 (Classifier); the 60 system statistics go to Tier 3 (Fingerprinter).")


# ---------------------------------------------------------- 5 classifier
def classifier(ctx: Ctx) -> None:
    ui, cfg = ctx.ui, ctx.cfg
    seq = ctx.report("seq")
    ui.io("Decides what kind of workload each one is, from its raw request sequence.",
          f"tokens [n, {fs.SEQ_LEN}, 4] from Tier 1 (STEP 4)",
          ["Trace Transformer: a small GPT-style (causal) model; each request = 4 token embeddings summed;",
           "trained in two steps: (1) generative: predict the next request, no labels; (2) fine-tune to the class;",
           f"stabiliser: the class changes only after {cfg.stabilizer.consecutive_wins} wins in a row, or at once if "
           f"confidence > {cfg.stabilizer.instant_switch_confidence:g}"],
          f"class probabilities [n, {len(CLASSES)}]  {ui.sym('to')}  stable class + confidence per workload  "
          f"{ui.sym('to')}  Guard, Policy, next cycle's class mix")

    try:
        bundle = ctx.client().bundle
    except Exception as e:  # noqa: BLE001 - no pulled models: show what is saved and carry on
        bundle = None
        ui.missing(f"pulled models ({e})", "pull")
    if bundle is not None and bundle.seq is not None:
        m = bundle.seq
        layer = m.encoder.layers[0]
        ui.sub("The model, read from the loaded object:")
        ui.table(["property", "value"], [
            ["type", f"{type(m).__name__} (causal Transformer encoder)"],
            ["layers x heads", f"{len(m.encoder.layers)} x {layer.self_attn.num_heads}"],
            ["width / feed-forward", f"{m.pos_emb.embedding_dim} / {layer.linear1.out_features}"],
            ["input", f"{m.seq_len} requests x {len(m.vocab)} tokens, vocabulary {list(m.vocab)} (+1 pad id each)"],
            ["output heads",
             f"{len(m.next_heads)} next-request heads + 1 class head ({m.cls_head.out_features} classes)"],
            ["parameters", f"[bold]{sum(p.numel() for p in m.parameters()):,}[/]"],
            ["weights", f"{cfg.huggingface.model_repo} @ {str(bundle.revision)[:12]}"]], left=2)
    elif bundle is not None:
        ui.note("no Trace Transformer in the pulled models: the Random Forest baseline is the classifier in use")

    got = ctx.snapshot()
    if got is None or got.get("cycle") is None:
        ui.note("no captured cycle to show: run `python -m critiq.cli demo` once without --no-live "
                f"(it saves the window to {ctx.cache_dir})")
    else:
        _where(ctx, got, got["cycle"])
    c = got.get("cycle") if got else None
    keys = got["keys"] if got else {}
    if c is not None and c.get("next_pred") is not None:
        np_ = c["next_pred"]
        ui.sub(f"Step 1, generative: given the requests so far, predict the next one ({keys[np_['actor_id']]}, "
               "last 5 positions of the real sequence)")
        rows = []
        for i in range(len(np_["actual"])):
            pw, aw = token_words(np_["predicted"][i]), token_words(np_["actual"][i])
            rows.append([f"{fs.SEQ_LEN - len(np_['actual']) + i + 1}"] + [
                f"{p} [green]{ui.sym('ok')}[/]" if p == a else f"{p} [red]{ui.sym('bad')}[/] [dim](was {a})[/]"
                for p, a in zip(pw, aw, strict=True)])
        ui.table(["position", "op predicted", "size predicted", "jump predicted", "gap predicted"], rows, left=5)
    pre = seq.get("pretraining") or {}
    if pre:
        ui.blank()
        acc, guess = pre.get("val_next_request_accuracy", {}), pre.get("most_common_guess_accuracy", {})
        ui.table(["token field", "next-request accuracy (model)", "always guessing the most common value"],
                 [[f, f"{100 * acc.get(f, float('nan')):.1f}%", f"{100 * guess.get(f, float('nan')):.1f}%"]
                  for f in fs.TOKEN_FIELDS],
                 title="Next-request prediction on validation data  (loss "
                       f"{pre.get('val_next_request_loss_nats', float('nan')):.2f} nats vs "
                       f"{pre.get('most_common_guess_loss_nats', float('nan')):.2f} for the guess)")
    elif not seq:
        ui.missing(ctx.research / "results" / "model_reports" / "seq_metrics.json", "train_clf")

    if c is not None:
        ui.sub(f"Step 2, classification of this cycle's workloads   class probabilities: float64 "
               f"[{len(c['decisions'])}, {len(CLASSES)}]")
        for d in c["decisions"]:
            probs = c["inference"].get(d["actor_id"], {}).get("probabilities", [0.0] * len(CLASSES))
            ui.print(f"   [bold]{keys[d['actor_id']]}[/]")
            for k, p in enumerate(probs):
                style = "green" if k == d["raw_class"] else "dim"
                ui.print(f"     {cls_name(k):<17} [{style}]{ui.hbar(p, 1.0, 40)}[/] {100 * p:5.1f}%")
            why = ("kept: same as before" if not d["changed"] else "switched")
            ui.print(f"     {ui.sym('to')} predicted [bold]{cls_name(d['raw_class'])}[/], confidence "
                     f"{100 * d['confidence']:.0f}%, margin {100 * d['margin']:.0f}%   {ui.sym('to')}  stable class "
                     f"[bold]{cls_name(d['stable_class'])}[/] ({why})")

    if seq:
        tg, missed = seq.get("targets", {}), set(seq.get("targets_missed", []))

        def gate(name: str, value: float) -> str:
            t = tg.get(name)
            if t is None:
                return f"{value:.3f}"
            ok = name not in missed
            return (f"[green]{value:.3f} {ui.sym('ok')}[/] (target >= {t:g})" if ok
                    else f"[yellow]{value:.3f} {ui.sym('warn')} narrow miss[/] (target >= {t:g})")

        ui.sub(f"Quality on the test period ({(seq.get('rows') or {}).get('test', 0):,} labelled windows never used "
               "for training):")
        ui.table(["measure", "result"], [
            ["macro-F1 (1.0 = perfect)", gate("macro_f1", seq.get("macro_f1", float("nan")))],
            ["latency-critical recall",
             gate("latency_critical_recall", seq.get("latency_critical_recall", float("nan")))],
            ["macro-F1 on the held-out device", f"{seq.get('macro_f1_holdout_traces', float('nan')):.3f}"],
            ["linear probe on the frozen pre-trained model (validation)",
             f"{seq.get('linear_probe_val_macro_f1', float('nan')):.3f}"]], left=1)
        pc = seq.get("per_class") or {}
        ui.table(["class", "precision", "recall", "F1", "test windows"],
                 [[k.replace("_", "-"), f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}",
                   f"{int(v['support']):,}"] for k, v in pc.items()])
        cm = np.asarray(seq.get("confusion_matrix") or [])
        if cm.size:
            ui.sub("Confusion matrix (rows = true class, columns = predicted; counts of test windows):")
            rows = []
            for i in range(len(cm)):
                tot = max(int(cm[i].sum()), 1)
                cells = []
                for j in range(len(cm)):
                    share = cm[i, j] / tot
                    style = "bold green" if i == j else ("red" if share > 0.05 else "yellow" if share > 0.01 else "dim")
                    cells.append(f"[{style}]{int(cm[i, j]):,}[/]")
                rows.append([cls_name(i), *cells])
            ui.table(["true \\ predicted", *[cls_name(j) for j in range(len(cm))]], rows)
        scratch, base = seq.get("no_pretraining") or {}, seq.get("rf_baseline") or {}
        ui.note("pre-training does not raise final accuracy: validation macro-F1 "
                f"{seq.get('val_macro_f1', float('nan')):.3f} with it, "
                f"{scratch.get('val_macro_f1', float('nan')):.3f} without.")
        ui.note(f"the Random Forest baseline scores {base.get('macro_f1', float('nan')):.4f}, but only because the "
                "labels are rules over the very features it reads; it re-learns the rules.")
    ui.next("the stable classes go to the Guard (Tier 4), the Policy (Tier 5), and into the next cycle's class mix.")


# ------------------------------------------------------- 6 fingerprinter
def _pca(ctx: Ctx) -> dict[str, Any] | None:
    """Fingerprints of a sample of saved cycles, projected to 2-D (cached)."""
    import pyarrow.parquet as pq

    cache = ctx.cache_dir / f"pca_{ctx.device}.npz"
    try:
        bundle = ctx.client().bundle
    except Exception:  # noqa: BLE001
        return None
    if bundle.vae is None:
        return None
    if cache.is_file():
        z = np.load(cache)
        if str(z["revision"]) == str(bundle.revision):
            return dict(z)
    staged = ctx.data_dir / "hub_staging" / "stage2" / "system_stats" / ctx.dataset / f"{ctx.device}_system.parquet"
    full = ctx.cfg.resolve_path("features") / ctx.dataset / f"{ctx.device}_system.parquet"
    src = staged if staged.is_file() else full
    if not src.is_file():
        ctx.ui.missing(full, "labels")
        return None
    parts, n = [], 0
    for batch in pq.ParquetFile(src).iter_batches(batch_size=20_000, columns=[*SYSTEM_STATS, "window_full"]):
        df = batch.to_pandas()
        parts.append(df.loc[df["window_full"], list(SYSTEM_STATS)].to_numpy(np.float64))
        n += len(parts[-1])
        if n >= 60_000:
            break
    S = np.vstack(parts)
    S = S[np.random.default_rng(int(ctx.cfg.seed)).choice(len(S), size=min(3000, len(S)), replace=False)]
    import torch

    from critiq.inference._vendor.critiq_models.io import mahalanobis_to_clusters

    with torch.no_grad():
        mu = bundle.vae.infer(torch.tensor((S - bundle.mean) / bundle.std, dtype=torch.float32))["mu"].numpy()
    mu = mu.astype(np.float64)
    center = mu.mean(axis=0)
    _, sv, vt = np.linalg.svd(mu - center, full_matrices=False)
    out = {"xy": (mu - center) @ vt[:2].T, "cluster": mahalanobis_to_clusters(mu, bundle.centers, bundle.cov)[1],
           "center": center, "axes": vt[:2], "explained": float((sv[:2] ** 2).sum() / (sv ** 2).sum()),
           "revision": np.asarray(str(bundle.revision)), "source": np.asarray(str(src))}
    np.savez(cache, **out)
    return out


def fingerprinter(ctx: Ctx) -> None:
    ui = ctx.ui
    vae = ctx.report("vae")
    ui.io("Summarises the state of the whole disk in 32 numbers and checks whether the situation is familiar.",
          "system statistics [60] from Tier 1 (STEP 4), standardised with the training mean and std",
          ["beta-VAE encoder 60 -> 128 -> 64 -> 32 gives the fingerprint; the decoder rebuilds the 60 numbers;",
           "reconstruction error and distance to the nearest of 8 known load patterns (k-means) measure familiarity;",
           "either one above its 99th percentile on validation data raises the out-of-distribution (OOD) flag"],
          f"fingerprint [32] + OOD flag + ready/not ready  {ui.sym('to')}  Guard (Tier 4) and Policy (Tier 5)")
    got = _need_cycle(ctx)
    current = None
    if got is not None:
        snap, c = got
        _where(ctx, snap, c)
        fp, thr = c["fingerprint"], c["thresholds"]
        ui.sub(f"INPUT   {_shape('system_stats', c['stats'])}   (the vector shown in STEP 4)")
        if fp is None:
            ui.print(f"   OUTPUT  fingerprint not ready in this cycle ({c['row']['fp_state']})")
        else:
            z = np.asarray(fp["vector"])
            current = z
            ui.sub(f"OUTPUT  {_shape('fingerprint (mean of the latent)', z)}")
            for i in range(0, len(z), 8):
                ui.print("   " + "  ".join(f"{v:+7.3f}" for v in z[i:i + 8]), markup=False)

            def check(value: float, limit: float) -> str:
                return (f"[green]{value:.2f} {ui.sym('ok')} below[/]" if value <= limit
                        else f"[yellow]{value:.2f} {ui.sym('warn')} above[/]") + f" the alarm level {limit:.2f}"

            ui.table(["familiarity check", "this cycle"], [
                ["reconstruction error", check(fp["recon_error"], thr.get("recon_error", float("inf")))],
                ["distance to the nearest known pattern",
                 check(fp["mahalanobis"], thr.get("mahalanobis", float("inf")))],
                ["nearest known pattern", f"#{fp['nearest_cluster']} of {len(ctx.client().bundle.centers)}"],
                ["out-of-distribution flag", "[yellow]UNFAMILIAR[/]" if any(fp["ood_flags"].values())
                 else f"[green]familiar {ui.sym('ok')}[/]"],
                ["state", "ready" if c["row"]["fp_state"] == "ready" else str(c["row"]["fp_state"])]], left=1)

    pca = _pca(ctx) if ctx.choose_device() else None
    if pca is not None:
        ui.blank()
        cur = None if current is None else (current - pca["center"]) @ pca["axes"].T
        charts.scatter(ctx, pca["xy"], pca["cluster"], cur, float(pca["explained"]))
    if vae:
        tg, missed = vae.get("targets", {}), set(vae.get("targets_missed", []))
        ui.sub(f"Quality (trained on {(vae.get('rows') or {}).get('train', 0):,} cycles):")
        ui.table(["measure", "result", "target"], [
            ["cluster separation (silhouette)",
             f"[green]{vae.get('silhouette', float('nan')):.3f} {ui.sym('ok')}[/]" if "silhouette" not in missed
             else f"[yellow]{vae.get('silhouette', float('nan')):.3f}[/]", f">= {tg.get('silhouette', '-')}"],
            ["active latent units",
             f"[yellow]{vae.get('active_units')} of {fs.FINGERPRINT_DIM} {ui.sym('warn')} missed[/]"
             if "active_units" in missed else f"[green]{vae.get('active_units')} {ui.sym('ok')}[/]",
             f">= {tg.get('active_units', '-')}"],
            ["next-cycle P99 prediction (R2)",
             f"[yellow]{vae.get('aux_r2_test', float('nan')):.3f} {ui.sym('warn')} missed: not used[/]"
             if "aux_r2_test" in missed else f"[green]{vae.get('aux_r2_test', float('nan')):.3f}[/]",
             f">= {tg.get('aux_r2', '-')}"],
            ["flagged unfamiliar: test period / held-out device",
             f"{100 * vae.get('ood_flag_rate_test', float('nan')):.1f}% / "
             f"{100 * vae.get('ood_flag_rate_holdout', float('nan')):.1f}%", "-"]], left=1)
    else:
        ui.missing(ctx.research / "results" / "model_reports" / "vae_metrics.json", "train_vae")
    ui.next("the fingerprint and the OOD flag go to the Guard (Tier 4) and the Policy (Tier 5).")


# ---------------------------------------------------------------- 7 guard
def guard(ctx: Ctx) -> None:
    ui, cfg = ctx.ui, ctx.cfg
    g = cfg.guard
    ui.io("Decides how far to trust the models in this cycle. Pure rules: this is the safety mechanism.",
          "OOD flag + ready (Tier 3)  ·  mean confidence + classes (Tier 2)  ·  requests seen  ·  change alarms",
          ["nine rules are checked in order; the first that applies sets the mode;",
           f"moving to a more aggressive mode needs the same target for {g.hysteresis_cycles} cycles in a row; "
           "moving to a safer mode is immediate;",
           f"safety cap: if more than {100 * float(g.p0_share_limit):.0f}% of workloads would be P0, all P0 are "
           "demoted to P1"],
          f"mode FULL / CLASS_ONLY / BYPASS + the reason  {ui.sym('to')}  Policy (Tier 5)")
    got = _need_cycle(ctx)
    if got is None:
        return
    snap, c = got
    row = c["row"]
    _where(ctx, snap, c)
    fp = c["fingerprint"]
    ui.sub("INPUT of this cycle:")
    ui.table(["signal", "value", "from"], [
        ["classifier available", "yes", "inference client"],
        ["requests seen so far", f"{c['n_seen']:,} (cold start below {g.cold_start_requests})", "Tier 1"],
        ["workloads on the device in the last cycles", str(c["n_present"]), "Tier 1"],
        ["class diversity (entropy over active workloads)", f"{row['entropy_bits']:.2f} bits "
         f"(homogeneous below {g.entropy_bypass_bits:g})", "Tier 2"],
        ["mean classifier confidence", f"{100 * row['mean_confidence']:.0f}% (low below "
         f"{100 * float(g.low_confidence):.0f}%)", "Tier 2"],
        ["fingerprint state / OOD flag", f"{row['fp_state']} / "
         + ("unfamiliar" if fp is not None and any(fp['ood_flags'].values()) else "familiar"), "Tier 3"],
        ["change-detector alarms (Page-Hinkley)", row.get("change_alarm") or "none", "Tier 1 signals"]], left=3)

    base = str(row["reason"]).split(";")[0].strip()
    decided = next((i for i, r in enumerate(GUARD_RULES) if any(base.startswith(k) for k in r[2])), None)
    ui.sub("RULE TRACE (checked top to bottom; the first rule that applies decides):")
    rows = []
    for i, (text, mode, _) in enumerate(GUARD_RULES):
        text = text.format(cold=g.cold_start_requests, cycles=g.entropy_bypass_cycles)
        if decided is None or i < decided:
            rows.append([str(i + 1), text, f"[dim]{mode}[/]", f"[green]{ui.sym('ok')} does not apply[/]"])
        elif i == decided:
            rows.append([str(i + 1), f"[bold]{text}[/]", f"[bold]{mode}[/]",
                         f"[bold cyan]{ui.sym('arrow')} THIS RULE DECIDES[/]"])
        else:
            rows.append([str(i + 1), f"[dim]{text}[/]", f"[dim]{mode}[/]", "[dim]not reached[/]"])
    ui.table(["#", "rule", "mode it sets", "this cycle"], rows, left=4)
    style = MODE_STYLE.get(row["mode"], "white")
    ui.print(f" [bold]OUTPUT[/]: mode [bold {style}]{row['mode']}[/]   logged reason: \"{row['reason']}\"   "
             f"(target mode {row['target_mode']}; hysteresis: "
             + ("holding the safer mode until the target repeats" if "hysteresis" in str(row["reason"])
                else "target reached") + ")")

    modes = snap["modes"]
    if modes:
        from rich.text import Text

        width = ui.width - 6
        strip = Text("   ")
        letters = {"FULL": "F", "CLASS_ONLY": "C", "BYPASS": "B"}
        for k in range(width):
            lo = int(k * len(modes) / width)
            chunk = modes[lo: max(int((k + 1) * len(modes) / width), lo + 1)]
            top = max(set(chunk), key=chunk.count)
            strip.append(letters[top] if ui.plain else ui.sym("bar"), style=MODE_STYLE[top])
        ui.sub(f"Guard mode over the whole window ({len(modes):,} cycles, left = start, right = end):")
        ui.console.print(strip)
        share = {m: modes.count(m) / len(modes) for m in MODE_STYLE}
        ui.print("   " + "    ".join(f"[{MODE_STYLE[m]}]{ui.sym('bar') if not ui.plain else letters[m]} {m}[/] "
                                     f"{100 * v:.0f}%" for m, v in share.items()))
    ui.next("the mode tells the Policy (Tier 5) where priorities may come from.")


# --------------------------------------------- 8 policy, actuator, feedback
def policy(ctx: Ctx) -> None:
    ui, cfg = ctx.ui, ctx.cfg
    mlp = ctx.report("mlp")
    ui.io("Chooses a priority per workload (Tier 5), hands it to the scheduler (Tier 6), measures the result (Tier 7).",
          "fingerprint [32] (Tier 3) + class one-hot [5] + confidence [1] (Tier 2) = 38 numbers per workload; "
          "the Guard's mode",
          ["FULL: the policy MLP (38 -> 64 -> 32 -> 4) picks P0..P3;   CLASS_ONLY: the fixed class map;   "
           "BYPASS: everyone back to P2;",
           "Actuator: only changed priorities are sent to mq-deadline (P0 real-time, P1/P2 best-effort, P3 idle);",
           f"Feedback: a workload with a request waiting over {cfg.feedback.max_wait_ms} ms is promoted one "
           "level next cycle"],
          f"priorities applied to the scheduler  {ui.sym('to')}  latencies of finished requests  {ui.sym('to')}  "
          "back to Tier 1 in the next cycle")
    got = _need_cycle(ctx)
    if got is not None:
        snap, c = got
        row, keys = c["row"], snap["keys"]
        _where(ctx, snap, c)
        cmap = {int(k): int(v) for k, v in cfg.class_map.items()}
        fp = c["fingerprint"]
        if fp is not None:
            X = np.asarray([policy_input(fp["vector"], d["raw_class"], d["confidence"]) for d in c["decisions"]],
                           dtype=np.float32)
            ui.sub(f"TIER 5 INPUT   {_shape('policy_input', X)}   = fingerprint [32] | class one-hot [5] | "
                   "confidence [1]")
            for d, x in zip(c["decisions"], X, strict=True):
                ui.print(f"   {keys[d['actor_id']]:<8} [{', '.join(f'{v:+.2f}' for v in x[:4])}, ... | "
                         f"{' '.join(str(int(v)) for v in x[32:37])} | {x[37]:.2f}]", markup=False)
        ui.sub(f"TIER 5 OUTPUT  (Guard mode this cycle: {row['mode']})")
        rows = []
        for d in c["decisions"]:
            inf = c["inference"].get(d["actor_id"], {})
            net = "-" if inf.get("priority") is None else \
                f"P{inf['priority']} ({100 * max(inf['priority_probabilities']):.0f}% sure)"
            final = c["priorities"].get(d["actor_id"], 2)
            rows.append([keys[d["actor_id"]], cls_name(d["stable_class"]), f"P{cmap.get(d['stable_class'], 2)}", net,
                         f"[bold]P{final}[/]", PRIORITY_CLASS[final]])
        ui.table(["workload", "class", "class-map priority", "MLP priority", "final priority", "mq-deadline class"],
                 rows, left=6)
        if row.get("p0_capped"):
            ui.note("the P0 share cap applied this cycle: all P0 were demoted to P1")

        changes = [(a, c["prev_priorities"].get(a, 2), p) for a, p in sorted(c["priorities"].items())
                   if c["prev_priorities"].get(a, 2) != p]
        ui.sub(f"TIER 6 ACTUATOR: {row['n_changed']} priority change(s) sent to mq-deadline this cycle")
        if changes:
            for a, old, new in changes:
                ui.print(f"   {keys.get(a, a)}: P{old} {ui.sym('to')} [bold]P{new}[/] ({PRIORITY_CLASS[new]})")
        else:
            ui.print("   none: every workload keeps the priority it already has", style="dim")
        ui.print(f"   over the whole window: {snap['priority_changes']:,} changes in {len(snap['modes']):,} cycles",
                 style="dim")

        ui.sub(f"TIER 7 FEEDBACK: {c['finished_n']} requests finished in this cycle")
        if c["finished_p99"]:
            ui.table(["request class (evaluation tag)", "P99 latency of this cycle's finished requests"],
                     [[cls_name(k) if k >= 0 else "unclassified", f"{v:.1f} ms"]
                      for k, v in sorted(c["finished_p99"].items())], left=1)
        ui.print(f"   workloads waiting too long (> {cfg.feedback.max_wait_ms} ms): {row['n_starved']} "
                 f"{ui.sym('dot')} starvation promotions over the whole window: {snap['starvation_promotions']:,}")

    rep = ctx.json(cfg.resolve_path("labels") / "priority_label_report.json")
    ui.sub("How the policy's training labels were made (counterfactual 'what if' simulation):")
    ui.print(f"   snapshot the simulator {ui.sym('to')} give one workload P0, P1, P2, P3 in turn {ui.sym('to')} "
             f"simulate {cfg.cost.horizon_cycles * cfg.cycle_ms / 1000:g} s ahead for each")
    ui.print(f"   {ui.sym('to')} cost of each = weighted P99 slowdown per class + starvation penalty")
    ui.print(f"   {ui.sym('to')} label = the class map's priority unless another lowers the cost by more than "
             f"{cfg.cost.min_gain:g}")
    if rep:
        ui.table(["labelled examples", "all priorities cost the same (disk not contended)",
                  "label differs from the class map"],
                 [[f"{int(rep['n']):,}", f"{100 * rep['tie_rate']:.1f}%",
                   f"{100 * rep.get('departs_from_class_map_rate', float('nan')):.1f}%"]], left=0)
    else:
        ui.missing(cfg.resolve_path("labels") / "priority_label_report.json", "labels")
    if mlp:
        ui.print(f"   policy MLP on validation labels: accuracy [bold]{mlp.get('accuracy', float('nan')):.3f}[/], "
                 f"macro-F1 {mlp.get('macro_f1', float('nan')):.3f}  (trained on "
                 f"{(mlp.get('rows') or {}).get('train', 0):,} examples)")
    over = ctx.table("overhead")
    if over is not None and len(over):
        ui.sub("What the seven tiers cost per cycle (measured over the saved experiments; budget "
               f"{cfg.cycle_ms:.0f} ms):")
        ui.table(["tier", "mean ms", "median ms", "P99 ms"],
                 [[("[bold]" + r.tier + "[/]") if r.tier == "total" else r.tier, f"{r.mean_ms:.2f}", f"{r.p50_ms:.2f}",
                   f"{r.p99_ms:.2f}"] for r in over.itertuples(index=False)])
        tot = over[over["tier"] == "total"]
        if len(tot):
            ui.print(f"   total [bold]{float(tot['mean_ms'].iloc[0]):.1f} ms of {cfg.cycle_ms:.0f} ms[/] "
                     f"(about {100 * float(tot['mean_ms'].iloc[0]) / float(cfg.cycle_ms):.0f}% of a cycle)")
    ui.next("STEP 9: what all of this does to latency, against plain mq-deadline.")
