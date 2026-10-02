"""``critiq demo``: a terminal walkthrough of the project, section by section, input → output.

Eleven sections (0–10): overview, dataset, shared devices, simulator, the seven
tiers on one real 500 ms cycle, the results against plain mq-deadline, and a
summary. It only reads: parsed traces, pulled models, saved tables. In live mode
it replays one busy window with the existing pipeline; ``--no-live`` shows the
window saved by the last live run instead. Needs the ``demo`` extra
(``rich`` and ``plotext``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from critiq.config import Config
from critiq.demo.ui import MISSING_LIBS, libs_available

__all__ = ["SECTIONS", "parse_sections", "run_demo"]

# (name in the progress trail, title of the banner, module, function)
SECTIONS: tuple[tuple[str, str, str, str], ...] = (
    ("Overview", "OVERVIEW — the problem, the idea, the seven tiers", "sections_data", "overview"),
    ("Dataset", "INPUT — the dataset (MSR Cambridge traces)", "sections_data", "dataset"),
    ("Devices", "SHARED DEVICES and the time split", "sections_data", "devices"),
    ("Simulator", "SIMULATOR and the baseline schedulers", "sections_data", "simulator"),
    ("Observer", "TIER 1 — OBSERVER (measures each workload)", "sections_tiers", "observer"),
    ("Classifier", "TIER 2 — CLASSIFIER (Trace Transformer)", "sections_tiers", "classifier"),
    ("Fingerprint", "TIER 3 — FINGERPRINTER (beta-VAE)", "sections_tiers", "fingerprinter"),
    ("Guard", "TIER 4 — GUARD (safety rules)", "sections_tiers", "guard"),
    ("Policy", "TIERS 5-7 — POLICY, ACTUATOR, FEEDBACK", "sections_tiers", "policy"),
    ("Results", "RESULTS — against plain mq-deadline", "sections_results", "results"),
    ("Summary", "SUMMARY — the whole project on one screen", "sections_results", "summary"),
)


def parse_sections(spec: str | int | None) -> list[int]:
    """``None`` → all sections; ``"9"``, ``"4-8"`` or ``"1,9"`` → those. Raises ``ValueError`` when out of range."""
    last = len(SECTIONS) - 1
    if spec is None or str(spec).strip() == "":
        return list(range(len(SECTIONS)))
    out: list[int] = []
    for part in str(spec).split(","):
        lo, _, hi = part.strip().partition("-")
        a, b = int(lo), int(hi) if hi else int(lo)
        if not 0 <= a <= b <= last:
            raise ValueError(f"section must be between 0 and {last}, got {part.strip()!r}")
        out.extend(range(a, b + 1))
    return sorted(set(out))


def _section(name: str, fn: str) -> Callable[[Any], None]:
    import importlib

    return getattr(importlib.import_module(f"critiq.demo.{name}"), fn)


def run_demo(cfg: Config, dataset: str = "msr", device: str | None = None, seed: int | None = None,
             duration_s: float = 600.0, live: bool = True, step: bool = False, section: str | int | None = None,
             plain: bool = False, save_figures: bool = False, list_sections: bool = False) -> int:
    """Print the walkthrough; returns a process exit code."""
    if not libs_available():
        print(MISSING_LIBS)
        return 1
    from critiq.demo.context import Ctx
    from critiq.demo.ui import UI

    try:
        chosen = parse_sections(section)
    except ValueError as e:
        print(f"--section: {e}")
        return 2
    ui = UI(plain=plain, step=step)
    last = len(SECTIONS) - 1
    if list_sections:
        ui.table(["section", "name", "what it shows"], [[str(i), s[0], s[1]] for i, s in enumerate(SECTIONS)], left=3)
        ui.print("   show one: python -m critiq.cli demo --section 9      a range: --section 4-8", style="dim")
        return 0

    logging.getLogger().setLevel(logging.WARNING)
    ctx = Ctx(cfg=cfg, ui=ui, dataset=dataset, device=device,
              seed=int(seed if seed is not None else cfg.eval.seeds[0]), duration_s=float(duration_s), live=live,
              save_figures=save_figures)
    devices = ctx.devices()
    if device is not None and device not in devices:
        ui.print(f" unknown device {device!r}; choose one of: {', '.join(devices) or '(no parsed traces)'}",
                 style="red", markup=False)
        return 2

    started, failed = time.time(), []
    trail = [s[0] for s in SECTIONS]
    for n, i in enumerate(chosen):
        name, title, module, fn = SECTIONS[i]
        ui.header(i, last, title, trail, i)
        try:
            _section(module, fn)(ctx)
        except KeyboardInterrupt:
            ui.note("interrupted")
            return 130
        except Exception as e:  # noqa: BLE001 - one broken screen must not stop a live presentation
            failed.append(name)
            logging.getLogger(__name__).debug("section %s failed", name, exc_info=True)
            ui.print(f" {ui.sym('warn')} this section could not be shown: {type(e).__name__}: {e}", style="red",
                     markup=False)
        if n < len(chosen) - 1:
            ui.pause()

    ui.blank()
    ui.rule()
    snap = ctx._cache.get("snapshot")
    sim = f" ({sum(snap['seconds'].values()):.0f} s of it simulating the live window)" if live and snap else ""
    mode = "live" if live else "saved results only (--no-live)"
    ui.print(f" walkthrough finished in {time.time() - started:.0f} s{sim} {ui.sym('dot')} mode: {mode}",
             style="dim")
    if failed:
        ui.note(f"sections with errors: {', '.join(failed)}")
    return 1 if failed else 0
