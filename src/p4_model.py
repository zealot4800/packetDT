"""Train a separate PacketDT artifact for the existing BMv2/Tofino pipeline."""
from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .comparison import model_directory
from .config import ExperimentConfig
from .packetdt import PacketDT
from .packetdt_state import P4_SUPPORTED_FEATURES

P4_MAX_DEPTH = 10


def train_p4_model(config: ExperimentConfig) -> tuple[Path, float]:
    """Train the online six-feature variant supported by the P4 backend.

    Writes model_p4.pkl and packetdt_p4_report.json next to the software
    model, and only when the trained variant fits the backend.
    """
    max_depth = min(config.packetdt.max_depth, P4_MAX_DEPTH)
    hardware_config = replace(config, packetdt=replace(
        config.packetdt,
        max_depth=max_depth,
        reference_depths=tuple(depth for depth in config.packetdt.reference_depths if depth <= max_depth),
        max_features=len(P4_SUPPORTED_FEATURES),
    ))
    output_dir = model_directory(config, PacketDT.key)
    with TemporaryDirectory(prefix="packetdt-p4-") as staging:
        staged = Path(staging)
        evaluation = PacketDT(hardware_config, candidate_features=P4_SUPPORTED_FEATURES).run(staged)
        if not evaluation.resources.target_feasible:
            raise ValueError(
                "trained PacketDT is outside the existing P4 backend limits; "
                "the existing model was not changed"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "model_p4.pkl"
        shutil.copy2(staged / "model.pkl", model_path)
        shutil.copy2(staged / "packetdt_report.json", output_dir / "packetdt_p4_report.json")
    return model_path, evaluation.macro_f1
