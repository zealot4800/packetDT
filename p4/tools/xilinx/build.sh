#!/usr/bin/env bash
set -euo pipefail

tool_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$tool_dir/../../.." && pwd)"
project_dir="$repo_dir/p4/build/xilinx/project"
framework_dir="${P4FPGA_FRAMEWORK_DIR:-$repo_dir/../machineLearningP4}"
python="${PACKETDT_PYTHON:-$repo_dir/.venv/bin/python}"
model="${PACKETDT_MODEL:-$repo_dir/results/CIC-IDS-2018/packetdt/model_p4.pkl}"
command="${1:-}"

if [[ ! -f "$framework_dir/p4fpga_framework/cli.py" ]]; then
    echo "P4 FPGA framework not found: $framework_dir" >&2
    echo "Set P4FPGA_FRAMEWORK_DIR to the machineLearningP4 checkout." >&2
    exit 1
fi

case "$command" in
    project-only)
        make -C "$repo_dir/p4" xilinx MODEL="$model"
        mkdir -p "$project_dir"
        cp "$tool_dir/project.yaml" "$tool_dir/topology.yaml" "$project_dir/"
        cp "$repo_dir/p4/xilinx/packetdt.p4" "$tool_dir/statedt_axis_throttle.v" \
            "$repo_dir/p4/xilinx/statedt_extern.sv" \
            "$tool_dir/statedt_extern_wrapper.v" \
            "$repo_dir/p4/build/xilinx/packetdt_model.svh" "$project_dir/"
        framework_command=(build --project-only)
        ;;
    build|program)
        echo "The AXI packet ports still need a U55C shell connection." >&2
        exit 2
        ;;
    *)
        echo "Usage: $0 project-only" >&2
        exit 2
        ;;
esac

PYTHONPATH="$framework_dir${PYTHONPATH:+:$PYTHONPATH}" \
    "$python" -m p4fpga_framework.cli \
    --project-dir "$project_dir" "${framework_command[@]}"
