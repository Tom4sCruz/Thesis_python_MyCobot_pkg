#!/usr/bin/env bash
# run_study.sh -- run ON THE LAPTOP: a study profile, driving the arm through the Jetson.
#
#   ./scripts/Vision/Profiles/run_study.sh human                  # Humanlike (study_human.py)
#   ./scripts/Vision/Profiles/run_study.sh robot                  # Robotlike (study_robot.py)
#   ./scripts/Vision/Profiles/run_study.sh robot --precompute off # any other args go to the script
#   ./scripts/Vision/Profiles/run_study.sh --setup                # one-time setup (= laptop_demo.sh --setup)
#
# On the Jetson, ./scripts/jetson_bridge.sh must be running.
# Note: the study scripts have no --on-hand option (unlike demo_*.py).
#
# Settings (env vars): JETSON_IP (192.168.50.2), BRIDGE_PORT (9000),
# ARMIK_VENV (~/.venv-py/armik312).
set -euo pipefail

JETSON_IP="${JETSON_IP:-192.168.50.2}"
LAPTOP_IP="${LAPTOP_IP:-192.168.50.1}"
BRIDGE_PORT="${BRIDGE_PORT:-9000}"
ARMIK_VENV="${ARMIK_VENV:-$HOME/.venv-py/armik312}"
CON="jetson-link"

cd "$(dirname "$(readlink -f "$0")")/../../.."    # the package root (thesis_armik_pkg/)
CALIB=scripts/Vision/base_calib.json
SELF="scripts/Vision/Profiles/run_study.sh"

usage() {
    echo "usage: $SELF human|robot [args for the study script]"
    echo "       $SELF --setup"
    exit 1
}

# one-time setup: same venv, udev rules and cable link as the demos
if [[ "${1:-}" == "--setup" ]]; then
    exec scripts/laptop_demo.sh --setup
fi

case "${1:-}" in
    human) SCRIPT=study_human.py; shift ;;
    robot) SCRIPT=study_robot.py; shift ;;
    *) usage ;;
esac

if [[ ! -x "$ARMIK_VENV/bin/python" ]]; then
    echo "!! no Python venv at $ARMIK_VENV -- run: $SELF --setup"
    exit 1
fi
# shellcheck disable=SC1091
source "$ARMIK_VENV/bin/activate"

if [[ -f "$CALIB" ]]; then
    echo "using $CALIB (teach-pairs correction)"
else
    echo "no $CALIB -- using the measured BASE_MARKER_POSE only"
fi

if [[ "$JETSON_IP" != 127.* ]] && ! ip -br addr | grep -qF " $LAPTOP_IP/"; then
    if nmcli -t -f NAME con show | grep -qx "$CON"; then
        echo "bringing the cable link up ($CON) ..."
        nmcli con up "$CON" || { echo "!! '$CON' did not come up -- is the cable plugged in?"; exit 1; }
    else
        echo "!! no '$CON' connection -- run: $SELF --setup"
        exit 1
    fi
fi

echo "waiting for the bridge at $JETSON_IP:$BRIDGE_PORT  (on the Jetson: ./scripts/jetson_bridge.sh) ..."
if ! python3 - "$JETSON_IP" "$BRIDGE_PORT" <<'EOF'
import socket, sys, time
host, port = sys.argv[1], int(sys.argv[2])
end = time.time() + 30
while True:
    try:
        socket.create_connection((host, port), timeout=1).close()
        break
    except OSError:
        if time.time() > end:
            sys.exit(1)
        time.sleep(1)
EOF
then
    echo "!! no bridge after 30 s -- is ./scripts/jetson_bridge.sh running on the Jetson?"
    exit 1
fi
sleep 0.5        # the bridge goes back to listening after that probe connection

echo "bridge up -- starting $SCRIPT"
exec python3 "scripts/Vision/Profiles/$SCRIPT" --port "socket://$JETSON_IP:$BRIDGE_PORT" "$@"
