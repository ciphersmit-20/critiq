"""Model-quality tables from the metrics pulled with the models
(``research/results/model_reports/*_metrics.json``): ``rf_metrics``, ``vae_quality``,
``mlp_metrics``. Experiment tables are written by the other calculation scripts;
this script lists any required table that is still missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from _common import get_cfg, log, tables_dir  # noqa: E402

from critiq.reporting import write_table  # noqa: E402

REQUIRED = ("main_comparison", "ablations", "robustness", "calibration", "rf_metrics", "vae_quality",
            "mlp_metrics", "overhead", "api_consistency")


def load(cfg, comp: str) -> dict | None:  # noqa: ANN001
    p = cfg.resolve_path("research") / "results" / "model_reports" / f"{comp}_metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main() -> int:
    cfg = get_cfg()
    out = tables_dir(cfg)
    rf = load(cfg, "rf")
    if rf:
        tg = rf.get("targets", {})
        rows = [{"metric": "macro_f1 (test)", "value": rf.get("macro_f1"), "target": tg.get("macro_f1")},
                {"metric": "latency_critical_recall", "value": rf.get("latency_critical_recall"),
                 "target": rf.get("targets", {}).get("latency_critical_recall")},
                {"metric": "inference_ms_500_actors", "value": rf.get("inference_ms_500_actors"), "target": None},
                {"metric": "msr_rule_agreement", "value": rf.get("msr_rule_agreement"), "target": None}]
        for cls, v in (rf.get("per_class") or {}).items():
            rows.append({"metric": f"{cls} precision/recall/F1",
                         "value": f"{v['precision']:.3f} / {v['recall']:.3f} / {v['f1-score']:.3f}", "target": None})
        write_table(pd.DataFrame(rows), out, "rf_metrics", title="Random Forest (FIU test period)")
    vrows = []
    for comp in ("vae", "vae_plain"):
        v = load(cfg, comp)
        if v:
            vrows.append({"variant": comp, "active_units": v.get("active_units"), "aux_r2_test": v.get("aux_r2_test"),
                          "silhouette": v.get("silhouette"), "ood_rate_test": v.get("ood_flag_rate_test"),
                          "ood_rate_holdout": v.get("ood_flag_rate_holdout", v.get("ood_flag_rate_alibaba")),
                          "recon_thr": (v.get("ood_thresholds") or {}).get("recon_error"),
                          "maha_thr": (v.get("ood_thresholds") or {}).get("mahalanobis"), "epochs": v.get("epochs")})
    if vrows:
        write_table(pd.DataFrame(vrows), out, "vae_quality",
                    title="beta-VAE quality (targets: active units >= 16, aux R2 >= 0.5, silhouette >= 0.3)")
    m = load(cfg, "mlp")
    if m:
        rows = [{"metric": "accuracy", "value": m.get("accuracy")}, {"metric": "macro_f1", "value": m.get("macro_f1")},
                {"metric": "evaluated on", "value": m.get("eval_split")}]
        rows += [{"metric": f"accuracy | actor class {k}", "value": v}
                 for k, v in (m.get("accuracy_per_actor_class") or {}).items()]
        write_table(pd.DataFrame(rows), out, "mlp_metrics", title="Policy MLP (priority labels, validation period)")
    missing = [t for t in REQUIRED if not (out / f"{t}.csv").is_file()]
    if missing:
        log.warning("tables not yet available: %s", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
