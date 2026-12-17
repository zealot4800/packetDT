"""Run architectures through the common evaluate-and-write pipeline."""
from __future__ import annotations

import contextlib
import gc
import io
import sys
from importlib import import_module
from pathlib import Path

from .comparison import model_directory
from .config import ExperimentConfig
from .degradation import flow_scaling_rows
from .evaluation import Architecture, ModelEvaluation, write_evaluation

# Result directory key -> (module, class), in reporting order. Modules load
# on demand so one architecture's dependencies are not needed to run another.
ARCHITECTURES = {
    "splidt": ("splidt", "SpliDT"),
    "llsy": ("llsy", "IISy"),
    "netbeacon": ("netbeacon", "NetBeacon"),
    "adaflow": ("adaflow", "AdaFlow"),
    "leo": ("leo", "LEO"),
    "packetdt": ("packetdt", "PacketDT"),
}
PROXY_NOTICE = "Capacity proxy: generic two-choice admission and majority-class fallback"


def architecture(key: str, config: ExperimentConfig) -> Architecture:
    module, name = ARCHITECTURES[key]
    return getattr(import_module(f".{module}", __package__), name)(config)


def run_model(key: str, config: ExperimentConfig, output_dir: Path | None = None) -> ModelEvaluation | None:
    """Train and evaluate one architecture and write all of its artifacts."""
    return architecture(key, config).run(output_dir)


def run_degradation(config: ExperimentConfig, *, capacity_proxy: bool = False) -> list[Path]:
    """Re-evaluate every architecture and refresh its metrics.csv and class_metrics.csv.

    SpliDT is evaluated from its saved search. The synthetic flow-scaling
    rows are added only on explicit opt-in.
    """
    if capacity_proxy:
        print(f"{PROXY_NOTICE}; not a paper-specific runtime.")
    written = []
    for key in ARCHITECTURES:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                evaluation = architecture(key, config).evaluate()
                rows = flow_scaling_rows(config, evaluation) if capacity_proxy else []
            written.append(write_evaluation(config, evaluation, model_directory(config, key), rows))
            del evaluation, rows
        except FileNotFoundError as exc:
            print(f"{key} skipped: {exc}", file=sys.stderr)
        finally:
            gc.collect()
    return written


def run_packetdt_scaling(config: ExperimentConfig) -> Path:
    """Run the capacity proxy on the saved PacketDT model, without retraining."""
    print("Using saved PacketDT model; no candidate search or MILP optimization.")
    print(f"{PROXY_NOTICE}; not packet replay.")
    evaluation = architecture("packetdt", config).evaluate_saved()
    return write_evaluation(config, evaluation, model_directory(config, "packetdt"),
                            flow_scaling_rows(config, evaluation))
