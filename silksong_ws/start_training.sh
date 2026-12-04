#!/usr/bin/env bash

set -eo pipefail

WORKSPACE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROS_SETUP="/opt/ros/jazzy/setup.bash"

if [[ ! -r "$ROS_SETUP" ]]; then
    printf '[launcher] No encuentro %s; instala o ajusta ROS 2 Jazzy.\n' "$ROS_SETUP" >&2
    exit 1
fi

if [[ ! -r "$WORKSPACE_DIR/install/setup.bash" ]]; then
    printf '[launcher] Falta install/setup.bash. Compila primero con colcon build.\n' >&2
    exit 1
fi

source "$ROS_SETUP"
source "$WORKSPACE_DIR/install/setup.bash"
set -u
cd "$WORKSPACE_DIR"

exec python3 "$WORKSPACE_DIR/start_training.py" "$@"
  