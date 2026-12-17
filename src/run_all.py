"""Train and evaluate every architecture on every dataset, then write the reports.

Each (dataset, architecture) job runs as its own `python -m src.main` process,
logs to results/logs/<dataset>/<architecture>.log and records its status and
timing in results/<dataset>/<architecture>/run.json. Jobs run in lanes: one lane
runs the five non-SpliDT architectures dataset by dataset, and --splidt-lanes
lanes share the SpliDT searches, largest dataset first. The two JSON reports of
src.report are rebuilt after every job, so they stay current during long runs.

Run with: python -m src.run_all [--resume] [--only splidt ...] [--config ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .comparison import model_directory
from .config import load_experiment_config
from .pipeline import ARCHITECTURES
from .report import RUN_RECORD, default_configs

LOG_DIRECTORY = Path("results/logs")
_report_lock = threading.Lock()
_print_lock = threading.Lock()


@dataclass(frozen=True)
class Job:
    key: str
    config_path: Path
    dataset: str
    directory: Path

    @property
    def log(self) -> Path:
        return LOG_DIRECTORY / self.dataset / f"{self.key}.log"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _say(message: str) -> None:
    with _print_lock:
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def _record(job: Job, **fields) -> None:
    job.directory.mkdir(parents=True, exist_ok=True)
    path = job.directory / RUN_RECORD
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(fields, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _complete(job: Job) -> bool:
    path = job.directory / RUN_RECORD
    return path.is_file() and json.loads(path.read_text()).get("status") == "complete"


def _rebuild_reports(config_paths: list[Path]) -> None:
    """Rebuild in a fresh process so report fixes apply during a long run."""
    command = [sys.executable, "-m", "src.report"]
    for path in config_paths:
        command += ["--config", str(path)]
    with _report_lock:
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:  # reporting must never stop the experiments
        _say("report rebuild failed:\n" + result.stderr[-2000:])


def run_job(job: Job, config_paths: list[Path]) -> bool:
    command = [sys.executable, "-m", "src.main", job.key, "--config", str(job.config_path)]
    job.log.parent.mkdir(parents=True, exist_ok=True)
    started, started_at = time.monotonic(), _now()
    base = dict(architecture=job.key, dataset=job.dataset, config=str(job.config_path),
                command=" ".join(command), log=str(job.log), started_at=started_at)
    _record(job, status="running", **base)
    _say(f"start  {job.dataset} / {job.key}")
    with job.log.open("w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    elapsed = time.monotonic() - started
    status = "complete" if code == 0 else "failed"
    _record(job, status=status, exit_code=code, finished_at=_now(),
            elapsed_seconds=round(elapsed, 1), **base)
    _say(f"{status:<8} {job.dataset} / {job.key} ({elapsed / 3600:.2f} h)"
         + ("" if code == 0 else f"; see {job.log}"))
    _rebuild_reports(config_paths)
    return code == 0


def _run_lane(jobs: list[Job], config_paths: list[Path]) -> list[bool]:
    return [run_job(job, config_paths) for job in jobs]


def _partition_bytes(config) -> int:
    paths = [config.dataset.directory / config.dataset.partition_file(n) for n in config.splidt.partition_counts]
    return sum(path.stat().st_size for path in paths if path.is_file())


def plan(config_paths: list[Path], only: set[str], resume: bool, splidt_lanes: int) -> list[list[Job]]:
    configs = [(path, load_experiment_config(str(path))) for path in config_paths]

    def job(key, path, config):
        return Job(key, path, config.dataset.name, model_directory(config, key))

    baselines = [job(key, path, config) for path, config in configs
                 for key in ARCHITECTURES if key != "splidt" and key in only]
    lanes = [baselines]
    if "splidt" in only:
        searches = sorted(configs, key=lambda item: _partition_bytes(item[1]), reverse=True)
        splidt = [[] for _ in range(max(1, splidt_lanes))]
        load = [0] * len(splidt)
        for path, config in searches:  # largest first onto the least loaded lane
            lane = load.index(min(load))
            splidt[lane].append(job("splidt", path, config))
            load[lane] += _partition_bytes(config)
        lanes.extend(splidt)
    if resume:
        lanes = [[item for item in lane if not _complete(item)] for lane in lanes]
    return [lane for lane in lanes if lane]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", type=Path,
                        help="dataset configuration (repeatable; default: every file in configs/datasets)")
    parser.add_argument("--only", nargs="+", choices=list(ARCHITECTURES), default=list(ARCHITECTURES))
    parser.add_argument("--resume", action="store_true", help="skip jobs whose run.json says complete")
    parser.add_argument("--splidt-lanes", type=int, default=2,
                        help="SpliDT searches run at once (each uses 16 worker processes)")
    args = parser.parse_args()

    config_paths = args.config or default_configs()
    lanes = plan(config_paths, set(args.only), args.resume, args.splidt_lanes)
    for number, lane in enumerate(lanes, 1):
        _say(f"lane {number}: " + ", ".join(f"{job.dataset}/{job.key}" for job in lane))
    with ThreadPoolExecutor(max_workers=max(1, len(lanes))) as executor:
        outcomes = [ok for lane in executor.map(lambda lane: _run_lane(lane, config_paths), lanes)
                    for ok in lane]
    _rebuild_reports(config_paths)
    failed = outcomes.count(False)
    _say(f"finished: {len(outcomes) - failed} complete, {failed} failed; "
         f"reports in results/report_results.json and results/report_models.json")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
