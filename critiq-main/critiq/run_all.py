"""``critiq run-all``: the whole project, unattended, from raw traces to SUMMARY.md.

Stages (each is skipped when already done, so the command can simply be re-run
after an interruption; progress lives in ``data/run_all_state.json``):

 1. check      raw traces present; Hugging Face login works (unless ``--offline``)
 2. parse      raw traces → unified Parquet (one file per volume)
 3. devices    shared devices: configured groups of volumes on one disk array
 4. calibrate  fit the HDD model to MSR response times
 5. features   Tier-1 actor features
 6. push1      stage-1 data → private HF dataset repo
 7. train_clf  notebook 01, executed locally on CPU → ``seq/`` (Trace Transformer) and
               ``rf/`` (baseline) on the model repo
 8. labels     pull the classifier; class-mix statistics, VAE targets, priority labels
 9. push2      stage-2 data → dataset repo
10. train_vae  notebook 02 → ``vae/`` and ``vae_plain/``
11. train_mlp  notebook 03 → ``mlp/``
12. deploy     notebook 04 → the HF Space API (skipped with ``--no-deploy``)
13. pull       download the final model snapshot
14. research   experiments + calculations → tables, figures, SUMMARY.md

The notebooks are the same files used in Colab; here their code cells run as a
plain Python script (no Jupyter kernel), with ``CONFIG`` overrides passed in the
``CRITIQ_NB_OVERRIDES`` environment variable. ``--offline`` trains and runs
everything without contacting Hugging Face (``dry_run`` notebooks, local model
folder) — useful for a first look or for testing.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from critiq.config import Config
from critiq.schema import DATASETS

logger = logging.getLogger(__name__)

STAGES: tuple[str, ...] = ("check", "parse", "devices", "calibrate", "features", "push1", "train_clf", "labels",
                           "push2", "train_vae", "train_mlp", "deploy", "pull", "research")
NOTEBOOKS = {"train_clf": "01_train_classifier.ipynb", "train_vae": "02_train_beta_vae.ipynb",
             "train_mlp": "03_train_policy_mlp.ipynb", "deploy": "04_deploy_hf_space.ipynb"}


@contextlib.contextmanager
def keep_awake():  # noqa: ANN201
    """Ask Windows not to idle-sleep while the pipeline runs.

    An application-level request (like a video player's): no setting is changed and
    it ends with the process. A closed lid still sleeps. No effect on other systems.
    """
    if sys.platform != "win32":
        yield
        return
    import ctypes

    continuous, system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(continuous)


class StageError(RuntimeError):
    """A stage cannot run yet (missing input the user must provide)."""


class RunAll:
    """Stage runner with persisted progress."""

    def __init__(self, cfg: Config, offline: bool = False, deploy: bool = True, jobs: int = -1) -> None:
        self.cfg = cfg
        self.offline = offline
        self.deploy_enabled = deploy and not offline
        self.jobs = jobs
        self.data = cfg.resolve_path("processed").parent
        self.work = self.data / "training"
        self.state_path = self.data / "run_all_state.json"
        self.state: dict[str, Any] = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {}
        self.project = cfg.root.parent  # CritiQ/ (holds critiq-main and critiq-colab)

    # ----------------------------------------------------------- plumbing
    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def _mark(self, stage: str, **info: Any) -> None:
        self.state[stage] = {"done": True, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
        self._save()

    def done(self, stage: str) -> bool:
        return bool(self.state.get(stage, {}).get("done"))

    def reset_from(self, stage: str) -> None:
        for s in STAGES[STAGES.index(stage):]:
            self.state.pop(s, None)
        self._save()

    @property
    def snapshot(self) -> Path:
        return self.work / "snapshot"

    def run_notebook(self, stage: str, overrides: dict[str, Any]) -> None:
        """Execute a notebook's code cells as a script (streams output to the log)."""
        import nbformat

        nb_path = self.project / "critiq-colab" / "notebooks" / NOTEBOOKS[stage]
        nb = nbformat.read(str(nb_path), as_version=4)
        code = "\n\n".join(c.source for c in nb.cells if c.cell_type == "code")
        code = code.replace("display(balance) if IN_COLAB else print(balance)", "print(balance)")
        self.work.mkdir(parents=True, exist_ok=True)
        script = self.work / f"{stage}.py"
        script.write_text("# generated from " + nb_path.name + "\n" + code, encoding="utf-8")
        env = dict(os.environ)
        env["CRITIQ_NB_OVERRIDES"] = json.dumps({
            "project_dir": str(self.project), "output_dir": str(self.work / "outputs"),
            "dry_run": self.offline, **overrides,
        })
        env["MPLBACKEND"] = "Agg"
        log_path = self.work / f"{stage}.log"
        logger.info("running %s (log: %s)", nb_path.name, log_path)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(script)], cwd=self.work, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace")
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                print(f"  [{stage}] {line}", end="")
            if proc.wait() != 0:
                raise RuntimeError(f"{nb_path.name} failed (exit {proc.returncode}); see {log_path}")

    def _copy_to_snapshot(self, *components: str) -> None:
        for comp in components:
            src = self.work / "outputs" / comp
            if src.is_dir():
                dst = self.snapshot / comp
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)

    def _pull(self) -> dict[str, Any]:
        from critiq.hub.pull_models import pull_models

        if self.offline:
            return pull_models(self.cfg, from_dir=self.snapshot)
        return pull_models(self.cfg)

    def _stage_dirs(self) -> tuple[Path, Path]:
        from critiq.hub.push_data import staging_dir

        return staging_dir(self.cfg, 1), staging_dir(self.cfg, 2)

    def _merged_data(self) -> Path:
        s1, s2 = self._stage_dirs()
        merged = self.work / "hf_data"
        shutil.rmtree(merged, ignore_errors=True)
        shutil.copytree(s1, merged)
        if s2.is_dir():
            shutil.copytree(s2, merged, dirs_exist_ok=True)
        return merged

    # -------------------------------------------------------------- stages
    def stage_check(self) -> None:
        from critiq.parsers import PARSERS

        raw = self.cfg.resolve_path("raw")
        found = {ds: len(PARSERS[ds].discover(raw / ds)) for ds in DATASETS if (raw / ds).is_dir()}
        if not any(found.values()):
            raise StageError(f"no raw traces found under {raw}; put the MSR .csv/.csv.gz files in {raw / 'msr'}")
        if self.cfg.labeling.label_source == "msr_behavior_rules" and not found.get("msr"):
            raise StageError(f"label_source is msr_behavior_rules but {raw / 'msr'} has no traces")
        user = None
        if not self.offline:
            from huggingface_hub import HfApi

            from critiq.hub.push_data import hf_token

            try:
                user = HfApi(token=hf_token()).whoami()["name"]
            except Exception as e:  # invalid/missing token
                raise StageError("Hugging Face login missing or invalid. Run:\n  python -c \"from huggingface_hub "
                                 "import login; login(token=input('Paste token: ').strip(), "
                                 f"add_to_git_credential=False)\"\n({e})") from e
            owner = str(self.cfg.huggingface.model_repo).split("/")[0]
            if user != owner:
                logger.warning("logged in as %s but repos belong to %s", user, owner)
        self._mark("check", traces=found, hf_user=user)

    def stage_parse(self) -> None:
        from critiq.parsers import PARSERS, ParseAbortError, make_parser
        from critiq.traces import list_traces

        raw, results = self.cfg.resolve_path("raw"), []
        for ds in DATASETS:
            files = PARSERS[ds].discover(raw / ds) if (raw / ds).is_dir() else []
            if not files:
                continue
            parser = make_parser(ds, self.cfg, max_devices=50 if ds == "alibaba" else None,
                                 time_window_s=(0.0, 3600.0) if ds == "alibaba" else None)
            done = set(list_traces(self.cfg, ds, volumes=True))
            for f in files:
                if PARSERS[ds].trace_name_for(f) in done:
                    continue
                try:
                    r = parser.parse(f, self.cfg.resolve_path("processed") / ds)
                    results.append(f"{ds}/{r.trace_name}: {r.rows_valid:,} rows")
                except ParseAbortError as e:
                    logger.error("skipping %s: %s", f.name, e)
        self._mark("parse", parsed=results)

    def stage_devices(self) -> None:
        from critiq.devices import build_devices, device_specs

        built = {}
        for ds in DATASETS:
            if device_specs(self.cfg, ds):
                built[ds] = {m["trace_name"]: {"actors": m["n_actors"], "disks": m["spindles"]}
                             for m in build_devices(self.cfg, ds)}
        self._mark("devices", **({"built": built} if built else {"skipped": "no devices configured"}))

    def stage_calibrate(self) -> None:
        from critiq.sim.calibrate import calibrate_msr
        from critiq.traces import list_traces

        if not list_traces(self.cfg, "msr", volumes=True):
            self._mark("calibrate", skipped="no MSR traces")
            return
        df = calibrate_msr(self.cfg, max_requests=2_000_000)
        self._mark("calibrate", hosts=len(df), meeting_target=int(df["meets_target"].sum()))

    def stage_features(self) -> None:
        from critiq.tier1_observer.observer import features_dir, write_actor_features
        from critiq.traces import list_traces

        for ds in DATASETS:
            names = [n for n in list_traces(self.cfg, ds)
                     if not (features_dir(self.cfg, ds) / f"{n}_actor.parquet").is_file()]
            if names:
                write_actor_features(self.cfg, ds, names)
        self._mark("features")

    def stage_push1(self) -> None:
        from critiq.hub.push_data import push_data
        from critiq.labeling.fiu_process_map import ProcessMapError

        try:
            res = push_data(self.cfg, 1, dry_run=self.offline)
        except ProcessMapError as e:
            raise StageError(f"{e}\n(labeling.label_source is fiu_process_map: the team must fill the map)") from e
        self._mark("push1", counts=res["counts"], commit=res["commit"])

    def stage_train_clf(self) -> None:
        s1, _ = self._stage_dirs()
        self.run_notebook("train_clf", {"local_data_dir": str(s1), "n_jobs": self.jobs})
        self._copy_to_snapshot("seq", "rf")
        self._mark("train_clf")

    def stage_labels(self) -> None:
        from critiq.inference.hub_local import HubLocalClient
        from critiq.labeling.stage2 import prepare_stage2

        info = self._pull()
        summary = prepare_stage2(self.cfg, HubLocalClient(self.cfg), n_jobs=self.jobs)
        self._mark("labels", pulled_commit=info["commit"], **summary)

    def stage_push2(self) -> None:
        from critiq.hub.push_data import push_data

        res = push_data(self.cfg, 2, dry_run=self.offline)
        self._mark("push2", counts=res["counts"], commit=res["commit"])

    def _model_overrides(self) -> dict[str, Any]:
        o: dict[str, Any] = {"local_data_dir": str(self._merged_data())}
        if self.offline:
            o["local_models_dir"] = str(self.snapshot)
        return o

    def stage_train_vae(self) -> None:
        self.run_notebook("train_vae", self._model_overrides())
        self._copy_to_snapshot("vae", "vae_plain")
        self._mark("train_vae")

    def stage_train_mlp(self) -> None:
        self.run_notebook("train_mlp", self._model_overrides())
        self._copy_to_snapshot("mlp")
        self._mark("train_mlp")

    def stage_deploy(self) -> None:
        if not self.deploy_enabled:
            self._mark("deploy", skipped="offline or --no-deploy")
            return
        self.run_notebook("deploy", self._model_overrides())
        self._mark("deploy", space_url=str(self.cfg.huggingface.space_url))

    def stage_pull(self) -> None:
        info = self._pull()
        self._mark("pull", commit=info["commit"], components=info["components"])

    def stage_research(self) -> None:
        from critiq.cli import main as cli_main
        from critiq.experiments import run_experiment

        names = ["main_comparison", "typical_load", "ablations", "robustness"]
        if self.deploy_enabled:
            names.append("api_consistency")
        for n in names:
            run_experiment(self.cfg, n, mode="hub_local" if n != "api_consistency" else None,
                           n_jobs=max(1, self.jobs if self.jobs > 0 else (os.cpu_count() or 2) - 1))
        args = ["calc", "all"]
        if self.cfg.source:
            args = ["--config", str(self.cfg.source), *args]
        if cli_main(args) != 0:
            raise RuntimeError("calculations failed")
        self._mark("research", summary=str(self.cfg.resolve_path("research") / "reports" / "SUMMARY.md"))

    # ------------------------------------------------------------------ run
    def run(self, until: str | None = None) -> None:
        with keep_awake():
            for stage in STAGES:
                if self.done(stage):
                    logger.info("[skip] %s (done %s)", stage, self.state[stage].get("at"))
                else:
                    logger.info("[stage] %s", stage)
                    t = time.time()
                    getattr(self, f"stage_{stage}")()
                    logger.info("[done] %s in %.1f min", stage, (time.time() - t) / 60)
                if stage == until:
                    break
