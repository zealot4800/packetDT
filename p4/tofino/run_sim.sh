#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_SDE="$(realpath "$ROOT_DIR/../TofinoSwitch/open-p4studio")"
SDE="${SDE:-$DEFAULT_SDE}"
SDE_INSTALL="${SDE_INSTALL:-$SDE/install}"
case "${PACKETDT_TOFINO_TARGET:-tofino}" in
    tofino|tofino1)
        TARGET=tofino
        SDE_ARCH=tf1
        BUILD_VARIABLE=TOFINO_BUILD_DIR
        DEFAULT_PORTS="$SCRIPT_DIR/ports.json"
        ;;
    tofino2)
        TARGET=tofino2
        SDE_ARCH=tf2
        BUILD_VARIABLE=TOFINO2_BUILD_DIR
        DEFAULT_PORTS="$SCRIPT_DIR/ports_tofino2.json"
        ;;
    *)
        echo "Unsupported PACKETDT_TOFINO_TARGET: ${PACKETDT_TOFINO_TARGET}" >&2
        exit 2
        ;;
esac
BUILD_DIR="${PACKETDT_TOFINO_BUILD_DIR:-$ROOT_DIR/p4/build/$TARGET}"
MODEL="${PACKETDT_MODEL:-$ROOT_DIR/results/CIC-IDS-2018/packetdt/model_p4.pkl}"
PORTS="${PACKETDT_PORTS:-$DEFAULT_PORTS}"

# Resolve caller-supplied relative paths before make changes directories.
for path_name in SDE SDE_INSTALL BUILD_DIR MODEL PORTS; do
    path_value="${!path_name}"
    if [[ "$path_value" != /* ]]; then
        printf -v "$path_name" '%s/%s' "$PWD" "$path_value"
    fi
done
CONF="$BUILD_DIR/packetdt.conf"

require_file() {
    if [[ ! -e "$1" ]]; then
        echo "Required file not found: $1" >&2
        exit 1
    fi
}

case "${1:-}" in
    build)
        require_file "$MODEL"
        make -C "$ROOT_DIR/p4" "$TARGET" \
            MODEL="$MODEL" \
            "$BUILD_VARIABLE=$BUILD_DIR" \
            BF_P4C="$SDE_INSTALL/bin/p4c"
        "$SDE_INSTALL/bin/p4c-gen-conf" \
            --conf-type BF-RT \
            --device "$TARGET" \
            --name packetdt \
            --outputdir "$BUILD_DIR" \
            --bfrt-name "$BUILD_DIR/bf-rt.json" \
            --installdir "$BUILD_DIR" \
            --p4-version p4-16 \
            --pipe pipe
        ;;
    setup)
        require_file "$SDE_INSTALL/bin/veth_setup.sh"
        exec sudo "$SDE_INSTALL/bin/veth_setup.sh" 2
        ;;
    model)
        require_file "$CONF"
        require_file "$PORTS"
        cd "$BUILD_DIR"
        exec env -u LD_LIBRARY_PATH \
            SDE="$SDE" SDE_INSTALL="$SDE_INSTALL" \
            "$SDE/run_tofino_model.sh" \
            --arch "$SDE_ARCH" -p packetdt -c "$CONF" -f "$PORTS"
        ;;
    switchd)
        require_file "$CONF"
        cd "$BUILD_DIR"
        exec env -u LD_LIBRARY_PATH \
            SDE="$SDE" SDE_INSTALL="$SDE_INSTALL" \
            "$SDE/run_switchd.sh" --arch "$SDE_ARCH" -c "$CONF"
        ;;
    *)
        echo "Usage: $0 {build|setup|model|switchd}" >&2
        echo "Select tofino2 with PACKETDT_TOFINO_TARGET=tofino2." >&2
        echo "Run setup once, then model and switchd in separate terminals." >&2
        exit 2
        ;;
esac
