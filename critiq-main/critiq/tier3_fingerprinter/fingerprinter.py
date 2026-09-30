"""Tier 3 Fingerprinter: interpret the beta-VAE output for the Guard.

The VAE runs behind the inference client; this tier only decides what its
output means for the current cycle:

* ``not_ready`` until the largest system window (256 requests) is full;
* ``unavailable`` when no fingerprint came back (no VAE, API failure, ablation);
* ``ood`` when reconstruction error or Mahalanobis distance exceed the
  thresholds published by ``/v1/spec`` (99th percentile on validation data).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from critiq.inference.contract import FingerprintResult


@dataclass
class FingerprintStatus:
    """Tier 3 verdict for one cycle."""

    state: str  # "ready" | "not_ready" | "unavailable"
    ood: bool = False
    fingerprint: list[float] | None = None
    recon_error: float = float("nan")
    mahalanobis: float = float("nan")
    nearest_cluster: int = -1
    pred_p99_log: float = float("nan")
    flags: dict[str, bool] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return self.state == "ready"


class Fingerprinter:
    """Compare VAE scores with the OOD thresholds."""

    def __init__(self, thresholds: dict[str, float] | None = None, ood_enabled: bool = True) -> None:
        self.thresholds = dict(thresholds or {})
        self.ood_enabled = ood_enabled

    def evaluate(self, window_ready: bool, fp: FingerprintResult | None) -> FingerprintStatus:
        if not window_ready:
            return FingerprintStatus("not_ready")
        if fp is None:
            return FingerprintStatus("unavailable")
        recon_thr = self.thresholds.get("recon_error", float("inf"))
        maha_thr = self.thresholds.get("mahalanobis", float("inf"))
        flags = {"recon": fp.recon_error > recon_thr, "mahalanobis": fp.mahalanobis > maha_thr}
        return FingerprintStatus(
            "ready", ood=self.ood_enabled and (flags["recon"] or flags["mahalanobis"]),
            fingerprint=list(fp.fingerprint), recon_error=fp.recon_error, mahalanobis=fp.mahalanobis,
            nearest_cluster=fp.nearest_cluster, pred_p99_log=fp.pred_p99_log, flags=flags,
        )
