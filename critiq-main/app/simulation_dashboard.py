"""CritiQ v2 — single-page simulation view.

Run from ``critiq-main``::

    streamlit run app/simulation_dashboard.py

Everything shown comes from :func:`critiq.pipeline.run_critiq` outputs or saved
runs in ``research/results/runs``; no metric is recomputed differently here.
Environment overrides (used by tests): ``CRITIQ_CONFIG`` (YAML path) and
``CRITIQ_ROOT`` (project root for relative paths).
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from critiq.config import load_config
from critiq.hub.pull_models import current_models
from critiq.inference.contract import CLASSES, InferenceUnavailable
from critiq.metrics import class_name, fairness, latency_cdf, per_class_percentiles, throughput
from critiq.pipeline import reference_class_tags, run_critiq
from critiq.runs import list_runs, load_run
from critiq.schema import DATASETS
from critiq.traces import list_traces, load_trace

st.set_page_config(page_title="CritiQ v2 simulation", page_icon="💽", layout="wide")

MODE_COLORS = {"FULL": "#2e7d32", "CLASS_ONLY": "#f9a825", "BYPASS": "#9e9e9e"}
PRIO_NAMES = {0: "P0", 1: "P1", 2: "P2", 3: "P3"}
TIER_NAMES = ["1 Observer", "2 Classifier", "3 Fingerprinter", "4 Guard", "5 Policy", "6 Actuator", "7 Feedback"]


@st.cache_resource
def get_config():
    return load_config(os.environ.get("CRITIQ_CONFIG") or None, root=os.environ.get("CRITIQ_ROOT") or None)


cfg = get_config()


def hf_links() -> list[tuple[str, str]]:
    p = cfg.root / "HUGGINGFACE.md"
    if not p.is_file():
        return []
    links = []
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*`?(https?://[^`|\s]+)`?", line)
        if m and "<hf-username>" not in m.group(2):
            links.append((m.group(1), m.group(2)))
    return links


@st.cache_data(ttl=60, show_spinner=False)
def space_health(url: str) -> dict[str, Any] | None:
    from critiq.inference.remote import RemoteClient

    try:
        return RemoteClient(url, timeout_s=5, max_retries=1).health()
    except Exception:  # placeholder URL, sleeping Space, no network
        return None


def get_client(mode: str):
    from critiq.inference.client import make_client

    key = f"client_{mode}"
    if key not in st.session_state:
        st.session_state[key] = make_client(cfg, mode)
    return st.session_state[key]


# ------------------------------------------------------------------ header
st.title("CritiQ v2 — learned disk I/O priorities, simulated")
st.caption("Every 500 ms CritiQ observes each actor's I/O, classifies it, fingerprints the whole workload, "
           "decides whether it is safe to act (Guard), and assigns priorities P0–P3 to the I/O scheduler.")
models = current_models(cfg)
h1, h2, h3, h4 = st.columns(4)
health = space_health(str(cfg.huggingface.space_url))
for col, label, value in (
    (h1, "Model revision", f"`{(models or {}).get('commit', 'none pulled')[:16]}`"),
    (h2, "Default inference mode", f"`{cfg.huggingface.inference_mode}`"),
    (h3, "Space health", "🟢 up" if health else "⚪ unreachable"),
):
    col.markdown(f"**{label}**<br>{value}", unsafe_allow_html=True)
links = hf_links()
with h4:
    st.markdown("**Hugging Face**")
    st.markdown("<br>".join(f"[{n}]({u})" for n, u in links) if links else "_links not set in HUGGINGFACE.md_",
                unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Simulation")
    available = [d for d in DATASETS if list_traces(cfg, d)]
    dataset = st.selectbox("Dataset", available or ["(no parsed traces)"])
    traces = list_traces(cfg, dataset) if available else []
    trace = st.selectbox("Trace", traces or ["-"])
    start_s = st.number_input("Segment start (s)", min_value=0.0, value=0.0, step=30.0)
    duration_s = st.number_input("Segment length (s)", min_value=5.0, value=60.0, step=15.0)
    baselines = st.multiselect("Compare with schedulers", ["noop", "mq_deadline", "kyber", "bfq"],
                               default=[str(cfg.sim.scheduler)])
    mode = st.radio("Inference mode", ["hub_local", "remote"],
                    index=0 if cfg.huggingface.inference_mode == "hub_local" else 1)
    seed = st.number_input("Seed", value=int(cfg.seed), step=1)
    speed = st.slider("Play speed (cycles/s)", 1, 20, 5)
    run_clicked = st.button("Run simulation", type="primary", disabled=not traces)


CRITIQ_LABEL = f"{cfg.sim.scheduler} + CritiQ"


def run_simulation() -> dict[str, Any]:
    t0 = int(start_s * 1e6)
    tr = load_trace(cfg, dataset, trace, t0, t0 + int(duration_s * 1e6))
    tr.events["ts_us"] -= t0
    client = get_client(mode)
    tags = reference_class_tags(cfg, tr, client)
    frames: list[dict[str, Any]] = []
    keys = tr.actor_map.set_index("actor_id")["actor_key"].to_dict()

    def grab(r: dict[str, Any]) -> None:
        frames.append({k: v for k, v in r.items() if k not in ("decisions", "actors", "system_stats", "inference")} |
                      {"decisions": [(d.actor_id, keys.get(d.actor_id, str(d.actor_id)), d.raw_class, d.confidence,
                                      d.stable_class, d.changed) for d in r["decisions"]]})

    critiq = run_critiq(tr, cfg, client, policy="critiq", eval_classes=tags, on_cycle=grab)
    results = {CRITIQ_LABEL: critiq}
    for s in baselines:
        results[s] = run_critiq(tr, cfg, None, scheduler=s, policy="baseline", eval_classes=tags)
    return {"frames": frames, "results": results, "label": f"{dataset}/{trace} [{start_s:g}s +{duration_s:g}s]",
            "seed": seed}


if run_clicked:
    with st.spinner("Simulating…"):
        try:
            st.session_state["sim"] = run_simulation()
            st.session_state["cycle"] = 0
        except (InferenceUnavailable, FileNotFoundError, ValueError) as e:
            st.error(f"Could not run: {e}")

sim = st.session_state.get("sim")

# ------------------------------------------------------------ live replay
st.subheader("Live replay")
if not sim:
    st.info("Pick a trace segment in the sidebar and press **Run simulation** — or load a saved run below.")
else:
    frames = sim["frames"]
    st.caption(sim["label"])
    if frames:
        c1, c2, c3, c4 = st.columns([1, 1, 1, 4])
        if c1.button("◀ step"):
            st.session_state["cycle"] = max(0, st.session_state["cycle"] - 1)
        if c2.button("step ▶"):
            st.session_state["cycle"] = min(len(frames) - 1, st.session_state["cycle"] + 1)
        playing = c3.toggle("play", value=False)
        idx = c4.slider("cycle", 0, len(frames) - 1, st.session_state["cycle"])
        st.session_state["cycle"] = idx
        f = frames[idx]
        prev = frames[idx - 1]["priorities"] if idx > 0 else {}

        m1, m2, m3, m4 = st.columns([2, 1, 1, 1])
        color = MODE_COLORS.get(f["mode"], "#555")
        m1.markdown(f"<div style='padding:8px 12px;border-radius:8px;background:{color};color:white'>"
                    f"<b>Guard: {f['mode']}</b><br><small>{f['reason']}</small></div>", unsafe_allow_html=True)
        m2.metric("Queue depth", f["queue_depth"])
        m3.metric("Arrivals this cycle", f["n_arrivals"])
        m4.metric("P99 completed (ms)", "—" if np.isnan(f["p99_ms_completed"]) else f"{f['p99_ms_completed']:.1f}")

        rows = []
        for aid, key, raw, conf, stab, _chg in f["decisions"]:
            p_now, p_old = f["priorities"].get(aid), prev.get(aid)
            arrow = "" if p_now is None or p_old is None or p_now == p_old else ("↑" if p_now < p_old else "↓")
            rows.append({"actor": key, "class": class_name(stab), "RF raw": class_name(raw),
                         "confidence": round(conf, 3), "priority": PRIO_NAMES.get(p_now, "—"), "change": arrow})
        left, right = st.columns([3, 2])
        left.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        spark = pd.DataFrame([{"cycle": fr["cycle_idx"], "P99 ms": fr["p99_ms_completed"]}
                              for fr in frames[max(0, idx - 120):idx + 1]])
        right.plotly_chart(px.line(spark, x="cycle", y="P99 ms", height=220).update_layout(
            margin=dict(l=10, r=10, t=10, b=10)), use_container_width=True)

        st.markdown("**Tier walkthrough (this cycle)**")
        tiers = st.columns(7)
        n_changed = f["n_changed"]
        texts = [
            f"{f['n_actors']} actors eligible<br>{f['n_arrivals']} arrivals<br>{f['ms_t1_observer']:.1f} ms",
            f"classes: {', '.join(sorted({class_name(d[4])[:6] for d in f['decisions']})) or '—'}"
            f"<br>mean conf {f['mean_confidence']:.2f}",
            f"{f['fp_state']}{' · OOD' if f['ood'] else ''}<br>recon {f['recon_error']:.3g}"
            f"<br>maha {f['mahalanobis']:.3g}",
            f"<b>{f['mode']}</b><br>entropy {f['entropy_bits']:.2f} bits<br>{f['change_alarm'] or 'no alarm'}",
            f"P0 share {f['p0_share']:.0%}{' (capped)' if f['p0_capped'] else ''}",
            f"{n_changed} priority change{'s' if n_changed != 1 else ''}",
            f"{f['n_starved']} starved actors<br>{f['n_completed']} completions",
        ]
        for col, name, text in zip(tiers, TIER_NAMES, texts, strict=True):
            col.markdown(f"<div style='border:1px solid #ddd;border-radius:8px;padding:6px;min-height:110px'>"
                         f"<b>{name}</b><br><small>{text}</small></div>", unsafe_allow_html=True)
        if playing and idx < len(frames) - 1:
            time.sleep(1.0 / speed)
            st.session_state["cycle"] = idx + 1
            st.rerun()


# -------------------------------------------------------------- comparison
def comparison(results: dict[str, Any], key: str) -> None:
    pcts = list(cfg.eval.percentiles)
    tabs = []
    for name, res in results.items():
        pc = per_class_percentiles(res.requests, pcts)
        pc["scheduler"] = name
        tabs.append(pc)
    pc = pd.concat(tabs, ignore_index=True)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(pc[pc["class"] != "all"], x="class", y="p99_ms", color="scheduler", barmode="group",
                          title="P99 latency by class", labels={"p99_ms": "P99 (ms)"}), use_container_width=True,
                   key=f"{key}_p99")
    fig = go.Figure()
    for name, res in results.items():
        x, y = latency_cdf(res.requests, cls=0)
        if len(x):
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name))
    fig.update_layout(title=f"Latency CDF — {CLASSES[0]}", xaxis_title="latency (ms)", yaxis_title="fraction",
                      xaxis_type="log")
    if not fig.data:
        fig.add_annotation(text="no latency-critical requests in this segment", showarrow=False,
                           xref="paper", yref="paper", x=0.5, y=0.5)
    b.plotly_chart(fig, use_container_width=True, key=f"{key}_cdf")
    summ = pd.DataFrame([{"scheduler": n, **throughput(r.requests), "jain": fairness(r.requests)}
                         for n, r in results.items()])
    c, d = st.columns(2)
    c.plotly_chart(px.bar(summ, x="scheduler", y="mb_s", title="Throughput (MB/s)"), use_container_width=True,
                   key=f"{key}_mbs")
    d.plotly_chart(px.bar(summ, x="scheduler", y="jain", title="Jain's fairness index", range_y=[0, 1]),
                   use_container_width=True, key=f"{key}_jain")


def guard_timeline(cycles: pd.DataFrame, key: str) -> None:
    if cycles.empty:
        st.caption("No cycle records (baseline run).")
        return
    fig = px.scatter(cycles, x="cycle_idx", y="mode", color="mode", color_discrete_map=MODE_COLORS,
                     hover_data=["reason"], height=260,
                     category_orders={"mode": ["FULL", "CLASS_ONLY", "BYPASS"]})
    fig.update_traces(marker=dict(size=5, symbol="line-ns-open"))
    st.plotly_chart(fig, use_container_width=True, key=f"{key}_guard")
    share = cycles["mode"].value_counts(normalize=True).rename("share").reset_index()
    st.caption(" · ".join(f"{r['mode']}: {r['share']:.0%}" for _, r in share.iterrows()))


if sim:
    st.subheader("Comparison")
    comparison(sim["results"], key="live")
    st.subheader("Guard timeline")
    guard_timeline(sim["results"][CRITIQ_LABEL].cycles, key="live")

# ----------------------------------------------------------- saved runs
st.subheader("Saved research runs")
runs = list_runs(cfg)
if runs.empty:
    st.caption("No saved runs yet (`critiq experiment <name>` or `critiq run` creates them).")
else:
    exps = sorted(runs["experiment"].unique())
    exp = st.selectbox("Experiment", exps)
    sub = runs[runs["experiment"] == exp]
    picked = st.multiselect("Runs", sub["run_id"].tolist(), default=sub["run_id"].tolist()[:2])
    if picked:
        loaded = {rid: load_run(Path(sub.loc[sub["run_id"] == rid, "path"].iloc[0])) for rid in picked}
        comparison(loaded, key="saved")
        critiq_runs = [r for r in loaded.values() if not r.cycles.empty]
        if critiq_runs:
            st.markdown("**Guard timeline (first CritiQ run selected)**")
            guard_timeline(critiq_runs[0].cycles, key="saved")
        st.dataframe(pd.DataFrame([r.meta for r in loaded.values()]), use_container_width=True, hide_index=True)
