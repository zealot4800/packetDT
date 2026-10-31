"""Train a separate PacketDT artifact for the existing BMv2/Tofino pipeline."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .config import ExperimentConfig
from .packetdt import PacketDT
from .packetdt_state import P4_SUPPORTED_FEATURES


def train_p4_model(config: ExperimentConfig) -> tuple[Path, float]:
    """Train the online six-feature variant supported by the P4 backend."""
    hardware_config = replace(
        config,
        packetdt=replace(config.packetdt, max_depth=min(config.packetdt.max_depth, 10),
                         reference_depths=tuple(depth for depth in config.packetdt.reference_depths
                                                if depth <= min(config.packetdt.max_depth, 10)),
                         max_features=6),
    )
    output_dir = Path("results") / config.dataset.name / "packetdt"
    with TemporaryDirectory(prefix="packetdt-p4-") as staging:
        staged = Path(staging)
        result = PacketDT(hardware_config, candidate_features=P4_SUPPORTED_FEATURES).run(staged)
        if not result.target_feasible:
            raise ValueError(
                "trained PacketDT is outside the existing P4 backend limits; "
                "the existing model was not changed"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "model_p4.pkl"
        shutil.copy2(staged / "model.pkl", model_path)
        shutil.copy2(staged / "packetdt_report.json", output_dir / "packetdt_p4_report.json")
    return model_path, result.macro_f1
