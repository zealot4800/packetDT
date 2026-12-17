"""Result locations: results/<dataset>/<model>/."""
from __future__ import annotations

from pathlib import Path

from .config import ExperimentConfig


def results_directory(config: ExperimentConfig) -> Path:
    return Path("results") / config.dataset.name


def model_directory(config: ExperimentConfig, key: str) -> Path:
    return results_directory(config) / key
