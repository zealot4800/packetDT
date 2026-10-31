from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from .config import ExperimentConfig, load_experiment_config
from .adaflow import run_adaflow
from .degradation import run_flow_count_metrics, run_saved_packetdt_scaling
from .leo import run_leo
from .llsy import run_iisy
from .netbeacon import run_netbeacon
from .packetdt import run_packetdt
from .tree import ModelResult
from .comparison import results_directory, splidt_results_directory


Runner = Callable[[ExperimentConfig, Path], ModelResult]
RUNNERS: dict[str, Runner] = {
    "llsy": run_iisy,
    "iisy": run_iisy,
    "netbeacon": run_netbeacon,
    "adaflow": run_adaflow,
    "leo": run_leo,
    "packetdt": run_packetdt,
}

MODEL_ORDER = ["splidt", "llsy", "netbeacon", "adaflow", "leo", "packetdt"]
MODEL_LABELS = {
    "splidt": "SpliDT",
    "llsy": "IIsy",
    "netbeacon": "NetBeacon",
    "adaflow": "AdaFlow",
    "leo": "LEO",
    "packetdt": "PacketDT",
}


def model_output_dir(config: ExperimentConfig, model: str) -> Path:
    if model == "splidt":
        return splidt_results_directory(config)
    return results_directory(config) / ("llsy" if model == "iisy" else model)


def run_one(command: str, config: ExperimentConfig, output: str | None = None) -> ModelResult | None:
    if command == "splidt":
        from .splidt_search import run_search

        directory = Path(output) if output else model_output_dir(config, "splidt")
        run_search(config, directory)
        print(f"Saved SpliDT search to {directory}")
        return
    model = "llsy" if command == "iisy" else command
    result = RUNNERS[command](config, model_output_dir(config, model))
    print(f"{result.model}: macro_f1={result.macro_f1}; weighted_f1={result.weighted_f1}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["splidt", "llsy", "iisy", "netbeacon", "adaflow", "leo", "packetdt", "packetdt-p4", "packetdt-scale", "degradation", "all"])
    parser.add_argument("--config", default="configs/datasets/cic_ids_2017.yaml")
    parser.add_argument("--capacity-proxy", action="store_true", help="Opt into generic synthetic pressure for degradation (not paper scalability)")
    parser.add_argument("--output", help="New output directory for splidt")
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    if args.capacity_proxy and args.command != "degradation":
        parser.error("--capacity-proxy applies only to degradation")
    if args.output and args.command != "splidt":
        parser.error("--output applies only to splidt")
    if args.command == "packetdt-p4":
        from .p4_model import train_p4_model

        model_path, macro_f1 = train_p4_model(config)
        print(f"PacketDT P4 variant: macro_f1={macro_f1}; model={model_path}")
        return
    if args.command == "packetdt-scale":
        output_path = run_saved_packetdt_scaling(config)
        print(f"Saved PacketDT scaling metrics to: {output_path}")
        return
    if args.command == "degradation":
        output_paths = run_flow_count_metrics(config, allow_capacity_proxy=args.capacity_proxy)
        print("Saved evaluation and synthetic capacity-proxy metrics to:" if args.capacity_proxy else
              "Saved evaluation metrics to:")
        for output_path in output_paths:
            print(output_path)
        return
    if args.command == "all":
        for model in MODEL_ORDER:
            try:
                run_one(model, config)
            except FileNotFoundError as exc:
                print(f"{MODEL_LABELS[model]} skipped: {exc}")
        return
    run_one(args.command, config, args.output)


if __name__ == "__main__":
    main()
