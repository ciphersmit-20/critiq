"""What the walkthrough shows: saved artifacts (read lazily) and one live busy window.

Nothing here changes the project: it reads the parsed traces, the pulled models,
the saved tables, and — in live mode — replays one window with the existing
pipeline. The only files written are a small cache under ``data/demo/`` (the
captured window, so ``--no-live`` can show the same cycle again) and, with
``--save-figures``, PNG charts under ``research/results/figures/demo/``.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import ACTOR_FEATURES
from critiq.inference.contract import feature_spec as fs

SERVER_ROLES = {"proj": "Project directories", "prn": "Print server", "prxy": "Firewall / web proxy",
                "web": "Web / SQL server", "usr": "User home directories", "src1": "Source control",
                "src2": "Source control", "stg": "Web staging", "hm": "Hardware monitoring", "mds": "Media server",
                "rsrch": "Research projects", "ts": "Terminal server", "wdev": "Test web server"}
SNAPSHOT_VERSION = 3


@dataclass
class Ctx:
    """Shared state of one walkthrough run."""

    cfg: Config
    ui: Any
    dataset: str = "msr"
    device: str | None = None
    seed: int = 42
    duration_s: float = 600.0
    live: bool = True
    save_figures: bool = False
    _cache: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ locations
    @property
    def research(self) -> Path:
        return self.cfg.resolve_path("research")

    @property
    def tables_dir(self) -> Path:
        return self.research / "results" / "tables"

    @property
    def data_dir(self) -> Path:
        return self.cfg.resolve_path("processed").parent

    @property
    def cache_dir(self) -> Path:
        d = self.data_dir / "demo"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def figures_dir(self) -> Path:
        d = self.research / "results" / "figures" / "demo"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---------------------------------------------------------- small files
    def json(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def report(self, component: str) -> dict[str, Any]:
        """A model's metrics (``research/results/model_reports/<component>_metrics.json``)."""
        key = f"report:{component}"
        if key not in self._cache:
            self._cache[key] = self.json(self.research / "results" / "model_reports" / f"{component}_metrics.json")
        return self._cache[key]

    def table(self, name: str, stage: str = "research") -> pd.DataFrame | None:
        """A saved results table, or ``None`` (after printing a notice) when it does not exist."""
        key = f"table:{name}"
        if key not in self._cache:
            p = self.tables_dir / f"{name}.csv"
            if not p.is_file():
                self.ui.missing(p, stage)
                self._cache[key] = None
            else:
                self._cache[key] = pd.read_csv(p)
        return self._cache[key]

    def stage_state(self) -> dict[str, Any]:
        return self.json(self.data_dir / "run_all_state.json")

    # ------------------------------------------------------------- devices
    def devices(self) -> list[str]:
        from critiq.traces import list_traces

        return list_traces(self.cfg, self.dataset)

    def volumes(self) -> list[str]:
        from critiq.traces import list_traces

        return list_traces(self.cfg, self.dataset, volumes=True)

    def choose_device(self) -> str | None:
        devs = self.devices()
        if self.device is None:
            self.device = "mix_b" if "mix_b" in devs else (devs[0] if devs else None)
        return self.device if self.device in devs else None

    # ------------------------------------------------------------- models
    def client(self) -> Any:
        if "client" not in self._cache:
            from critiq.inference.hub_local import HubLocalClient

            self._cache["client"] = HubLocalClient(self.cfg)
        return self._cache["client"]

    # ---------------------------------------------------------- the window
    def snapshot_path(self) -> Path:
        return self.cache_dir / f"snapshot_{self.device}_s{self.seed}_{int(self.duration_s)}s.pkl"

    def _saved_snapshot(self) -> dict[str, Any] | None:
        p = self.snapshot_path()
        if not p.is_file():
            return None
        try:
            with p.open("rb") as fh:
                snap = pickle.load(fh)  # noqa: S301 - our own cache file
        except Exception:  # noqa: BLE001 - an unreadable cache is the same as no cache
            return None
        return snap if isinstance(snap, dict) and snap.get("version") == SNAPSHOT_VERSION else None

    def peek_snapshot(self) -> dict[str, Any] | None:
        """The captured window if one is at hand (this run's, or the cache file). Never simulates."""
        if "snapshot" in self._cache:
            return self._cache["snapshot"]
        return self._saved_snapshot() if self.choose_device() is not None else None

    def snapshot(self) -> dict[str, Any] | None:
        """The captured busy window: simulated now (live) or loaded from the cache (``--no-live``)."""
        if "snapshot" in self._cache:
            return self._cache["snapshot"]
        snap = None
        if self.choose_device() is not None:
            if self.live:
                snap = capture(self)
                with self.snapshot_path().open("wb") as fh:
                    pickle.dump(snap, fh)
            else:
                snap = self._saved_snapshot()
        self._cache["snapshot"] = snap
        return snap


# ------------------------------------------------------------------ capture
def _score(row: dict[str, Any]) -> int:
    """How instructive a cycle is: FULL mode, a latency-critical workload, several classes, a priority change."""
    d, pr = row["decisions"], row["priorities"]
    return ((row["mode"] == "FULL") * 8 + any(x.stable_class == 0 for x in d) * 5 + (len(d) >= 2) * 4
            + (len({x.stable_class for x in d}) > 1) * 2 + (len(set(pr.values())) > 1) * 2
            + (row["n_changed"] > 0) * 2 + (len(d) >= 3) + (row["cycle_idx"] > 40))


def capture(ctx: Ctx) -> dict[str, Any]:
    """Replay one busy test window under plain mq-deadline, the static map and CritiQ; keep one cycle in detail."""
    from critiq.labeling.behavior_rules import apply_rules
    from critiq.metrics import latency_cdf, per_class_percentiles
    from critiq.pipeline import reference_class_tags, run_critiq
    from critiq.segments import seeded_segment
    from critiq.sim.engine import RequestArrays
    from critiq.tier1_observer.tokens import request_tokens
    from critiq.tier1_observer.windows import RequestIndex

    cfg, ui = ctx.cfg, ctx.ui
    client = ctx.client()
    with ui.console.status(ui.text("loading the busy window ..."), spinner="dots"):
        seg = seeded_segment(cfg, ctx.dataset, ctx.device, "test", ctx.duration_s, ctx.seed, "busy", 0.1)
        tags = reference_class_tags(cfg, seg, client)
    keys = seg.actor_map.set_index("actor_id")["actor_key"].astype(str).to_dict()
    t0_s = float(seg.name.split("@")[1].rstrip("s")) if "@" in seg.name and seg.name.endswith("s") else 0.0

    best: dict[str, Any] = {}
    modes: list[str] = []
    prev: dict[str, dict[int, int]] = {"prios": {}}

    def grab(row: dict[str, Any]) -> None:
        modes.append(row["mode"])
        sc = _score(row)
        if row["decisions"] and sc > best.get("score", -1):
            best.clear()
            best.update(score=sc, row=row, prev=dict(prev["prios"]))
        prev["prios"] = dict(row["priorities"])

    results, seconds = {}, {}
    import time

    for label, policy, hook in (("mq_deadline", "baseline", None), ("static_map", "static_map", None),
                                ("critiq", "critiq", grab)):
        with ui.console.status(ui.text(f"simulating the window: {label} ..."), spinner="dots"):
            t = time.time()
            results[label] = run_critiq(seg, cfg, None if policy == "baseline" else client, policy=policy,
                                        eval_classes=tags, on_cycle=hook)
            seconds[label] = time.time() - t

    snap: dict[str, Any] = {
        "version": SNAPSHOT_VERSION, "device": ctx.device, "seed": ctx.seed, "dataset": ctx.dataset,
        "duration_s": ctx.duration_s, "t0_s": t0_s, "n_requests": len(seg.events), "spindles": seg.spindles,
        "keys": keys, "cycle_ms": float(cfg.cycle_ms), "seconds": seconds, "modes": modes,
        "classifier": client.bundle.classifier, "revision": client.revision,
        "mode_share": results["critiq"].meta.get("mode_share", {}),
        "priority_changes": results["critiq"].meta.get("priority_changes", 0),
        "starvation_promotions": results["critiq"].meta.get("starvation_promotions", 0),
        "per_class": {k: per_class_percentiles(r.requests, [50, 95, 99]) for k, r in results.items()},
        "cdf": {k: latency_cdf(r.requests, cls=0, points=200) for k, r in results.items()},
        "cycle": None,
    }
    if not best:
        return snap

    row = best["row"]
    cyc = int(cfg.cycle_ms * 1000)
    t_end = int(row["t_end_us"])
    ev = seg.events
    ts = ev["ts_us"].to_numpy(np.int64)
    window_us = int(float(cfg.features.actor_window_s) * 1e6)
    in_window = (ts >= t_end - window_us) & (ts < t_end)
    win = ev.loc[in_window, ["ts_us", "actor_id", "op", "offset_bytes", "size_bytes"]].copy()
    win["workload"] = win["actor_id"].map(keys)
    actors = row["actors"]
    ids = [int(a.actor_id) for a in actors]
    feats = np.vstack([np.asarray(a.features, dtype=np.float64) for a in actors])
    tokens = None if actors[0].tokens is None else np.stack([np.asarray(a.tokens) for a in actors])
    rules = apply_rules(pd.DataFrame(feats, columns=list(ACTOR_FEATURES)), cfg.labeling.behavior_rules)
    inf = row["inference"]
    by_actor = {a.actor_id: a for a in (inf.actors if inf is not None else [])}
    fp = inf.fingerprint if inf is not None else None

    # the last requests of one workload, raw values next to tokens (rebuilt with the Observer's own code)
    detail, next_pred = None, None
    if tokens is not None:
        idx = RequestIndex.build(RequestArrays.from_frame(ev), seg.n_actors)
        tok_all = request_tokens(idx)
        iops = ACTOR_FEATURES.index("iops")  # prefer a full sequence, then a busy latency-critical workload
        pick = int(np.argmax([(tokens[i][:, 0] < fs.TOKEN_VOCAB[0]).sum() * 1000 + feats[i][iops]
                              * (row["decisions"][i].stable_class == 0) for i in range(len(ids))]))
        a = ids[pick]
        pos = idx.actor_pos[a]
        hi, lo = int(np.searchsorted(ts, t_end, side="left")), int(np.searchsorted(ts, t_end - window_us, side="left"))
        start, end = int(np.searchsorted(pos, lo, side="left")), int(np.searchsorted(pos, hi, side="left"))
        rows = pos[max(start, end - fs.SEQ_LEN):end]
        detail = {
            "actor_id": a, "pad": fs.SEQ_LEN - len(rows),
            "table": pd.DataFrame({
                "ts_us": ts[rows], "op": ev["op"].to_numpy()[rows], "size_bytes": ev["size_bytes"].to_numpy()[rows],
                "jump_bytes": idx.jump[rows], "gap_us": idx.gap_prev[rows], "has_prev": idx.has_prev[rows],
                "tok_op": tok_all[rows, 0], "tok_size": tok_all[rows, 1], "tok_jump": tok_all[rows, 2],
                "tok_gap": tok_all[rows, 3]}),
            "matches_pipeline": bool(np.array_equal(tokens[pick][fs.SEQ_LEN - len(rows):], tok_all[rows])),
        }
        if client.bundle.seq is not None:
            import torch

            model = client.bundle.seq
            with torch.no_grad():
                t = torch.as_tensor(tokens[pick][None].astype(np.int64))
                logits = model.next_logits(model.hidden(t))
            pred = np.stack([lg[0].argmax(-1).numpy() for lg in logits], axis=1)  # (seq, 4): prediction of t + 1
            next_pred = {"actor_id": a, "predicted": pred[-6:-1], "actual": tokens[pick][-5:].astype(np.int64)}

    finished = results["critiq"].requests
    fin = finished[(finished["finish_us"] >= t_end - cyc) & (finished["finish_us"] < t_end)]
    snap["cycle"] = {
        "row": {k: v for k, v in row.items() if k not in ("actors", "system_stats", "inference", "decisions",
                                                           "priorities")},
        "actor_ids": ids, "features": feats, "tokens": tokens, "stats": np.asarray(row["system_stats"]),
        "decisions": [{"actor_id": int(d.actor_id), "raw_class": int(d.raw_class), "confidence": float(d.confidence),
                       "margin": float(d.margin), "stable_class": int(d.stable_class), "changed": bool(d.changed)}
                      for d in row["decisions"]],
        "inference": {int(i): {"probabilities": list(by_actor[i].probabilities), "priority": by_actor[i].priority,
                               "priority_probabilities": by_actor[i].priority_probabilities}
                      for i in ids if i in by_actor},
        "fingerprint": None if fp is None else {
            "vector": np.asarray(fp.fingerprint), "recon_error": fp.recon_error, "mahalanobis": fp.mahalanobis,
            "nearest_cluster": fp.nearest_cluster, "pred_p99_log": fp.pred_p99_log, "ood_flags": dict(fp.ood_flags)},
        "thresholds": dict(client.spec().ood_thresholds),
        "priorities": {int(k): int(v) for k, v in row["priorities"].items()},
        "prev_priorities": {int(k): int(v) for k, v in best["prev"].items()},
        "n_seen": int(np.searchsorted(ts, t_end, side="left")),
        "n_present": int(ev.loc[(ts >= t_end - int(cfg.guard.entropy_bypass_cycles) * cyc) & (ts < t_end),
                                "actor_id"].nunique()),
        "window_head": win.head(10).reset_index(drop=True), "window_n": int(in_window.sum()),
        "window_per_workload": win["workload"].value_counts().to_dict(),
        "rule_class": [int(c) for c in rules[0]], "rule_name": [str(r) for r in rules[1]],
        "token_detail": detail, "next_pred": next_pred,
        "finished_n": len(fin),
        "finished_p99": {int(c): float(np.percentile(g["total_us"], 99)) / 1000
                         for c, g in fin.groupby("eval_cls") if len(g)},
    }
    return snap
