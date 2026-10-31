"""Result paths for architecture-specific evaluations."""
from __future__ import annotations

from pathlib import Path

from .config import ExperimentConfig


def results_directory(config: ExperimentConfig) -> Path:
    return Path("results") / config.dataset.name


def splidt_results_directory(config: ExperimentConfig) -> Path:
    """Use one canonical result directory regardless of the search budget."""
    return results_directory(config) / "splidt"

