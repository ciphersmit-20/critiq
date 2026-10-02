"""Smoke tests of the terminal walkthrough (``critiq demo``) on tiny synthetic fixtures."""

from __future__ import annotations

import pytest

pytest.importorskip("rich")
pytest.importorskip("plotext")

from critiq.demo import SECTIONS, parse_sections, run_demo  # noqa: E402
from critiq.demo.ui import WIDTH  # noqa: E402
from critiq.hub.pull_models import pull_models  # noqa: E402
from tests.helpers import make_models, make_processed_trace  # noqa: E402


@pytest.fixture
def project(tmp_path, cfg):
    """A temporary project with one parsed trace and pulled models, but no saved results."""
    make_processed_trace(cfg, "msr", "m1", n=8000, duration_s=40.0, seed=4)
    pull_models(cfg, from_dir=make_models(tmp_path / "snapshot", with_seq=True))
    return cfg


def test_parse_sections() -> None:
    assert parse_sections(None) == list(range(len(SECTIONS))) == list(range(11))
    assert parse_sections(9) == [9] and parse_sections("4-8") == [4, 5, 6, 7, 8] and parse_sections("9,1") == [1, 9]
    for bad in ("11", "-1", "8-4"):
        with pytest.raises(ValueError):
            parse_sections(bad)


def test_list_and_bad_arguments(project, capsys) -> None:
    assert run_demo(project, list_sections=True, plain=True) == 0
    out = capsys.readouterr().out
    assert all(name in out for name, *_ in SECTIONS)
    assert run_demo(project, section="12", plain=True) == 2
    assert run_demo(project, device="nope", plain=True) == 2


def test_overview_and_results_without_saved_artifacts(project, capsys) -> None:
    assert run_demo(project, live=False, section=0, plain=True) == 0
    out = capsys.readouterr().out
    for part in ("STEP 0 / 10", "[1] OBSERVER", "[7] FEEDBACK", "Next:", "walkthrough finished"):
        assert part in out, part
    assert out.isascii()  # --plain

    assert run_demo(project, live=False, section=9, plain=True) == 0  # no tables: a notice, not an error
    out = capsys.readouterr().out
    assert "STEP 9 / 10" in out and "not found" in out and "run-all --restart-from research" in out
    assert max(len(line) for line in out.splitlines()) <= WIDTH


def test_live_walkthrough_shows_every_tier_input_and_output(project, capsys) -> None:
    assert run_demo(project, device="m1", duration_s=20.0, plain=True) == 0
    out = capsys.readouterr().out
    for part in ("STEP 1 / 10", "STEP 4 / 10", "features: float64 [", "tokens: int", ", 32, 4]",
                 "system_stats: float64 [60]", "STEP 5 / 10", "TraceTransformer", "class probabilities",
                 "STEP 6 / 10", "fingerprint",
                 "STEP 7 / 10", "RULE TRACE", "THIS RULE DECIDES", "STEP 8 / 10", "TIER 6 ACTUATOR", "TIER 7 FEEDBACK",
                 "STEP 10 / 10", "live window"):
        assert part in out, part
    assert out.count("What it does") == 9 and out.count("Next:") == 10  # sections 0 and 10 have no INPUT/OUTPUT block
    assert "could not be shown" not in out
    assert max(len(line) for line in out.splitlines()) <= WIDTH

    # the window of the live run is cached, so --no-live shows the same cycle without simulating
    assert run_demo(project, device="m1", duration_s=20.0, live=False, section="4-8") == 0
    out = capsys.readouterr().out
    assert "saved window" in out and "RULE TRACE" in out and "could not be shown" not in out
