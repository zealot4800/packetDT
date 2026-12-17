"""Command line entry point: python -m src.main <command> --config <dataset yaml>."""
from __future__ import annotations

import argparse

from .comparison import model_directory
from .config import load_experiment_config
from .pipeline import ARCHITECTURES, architecture, run_degradation, run_model, run_packetdt_scaling

ALIASES = {"iisy": "llsy"}
COMMANDS = [*ARCHITECTURES, *ALIASES, "packetdt-p4", "packetdt-scale", "degradation", "all"]


def run_one(key: str, config, output: str | None = None) -> None:
    evaluation = run_model(key, config, output)
    if evaluation is None:
        print(f"Saved SpliDT search to {output or model_directory(config, key)}")
    else:
        print(f"{evaluation.label}: macro_f1={evaluation.macro_f1}; weighted_f1={evaluation.weighted_f1}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", default="configs/datasets/cic_ids_2017.yaml")
    parser.add_argument("--capacity-proxy", action="store_true", help="Opt into generic synthetic pressure for degradation (not paper scalability)")
    parser.add_argument("--output", help="New output directory for splidt")
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    command = ALIASES.get(args.command, args.command)
    if args.capacity_proxy and command != "degradation":
        parser.error("--capacity-proxy applies only to degradation")
    if args.output and command != "splidt":
        parser.error("--output applies only to splidt")

    if command == "packetdt-p4":
        from .p4_model import train_p4_model

        model_path, macro_f1 = train_p4_model(config)
        print(f"PacketDT P4 variant: macro_f1={macro_f1}; model={model_path}")
    elif command == "packetdt-scale":
        print(f"Saved PacketDT scaling metrics to: {run_packetdt_scaling(config)}")
    elif command == "degradation":
        output_paths = run_degradation(config, capacity_proxy=args.capacity_proxy)
        print("Saved evaluation and synthetic capacity-proxy metrics to:" if args.capacity_proxy else
              "Saved evaluation metrics to:")
        for output_path in output_paths:
            print(output_path)
    elif command == "all":
        for key in ARCHITECTURES:
            try:
                run_one(key, config)
            except FileNotFoundError as exc:
                print(f"{architecture(key, config).label} skipped: {exc}")
    else:
        run_one(command, config, args.output)


if __name__ == "__main__":
    main()
