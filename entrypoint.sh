#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/jazzy/setup.bash
cd /workspace/project
source /workspace/project/install/setup.bash
set -u

if [[ -n "${XAUTHORITY:-}" && ! -s "${XAUTHORITY}" ]]; then
    unset XAUTHORITY
fi

if (($#)); then
    exec "$@"
fi

pids=()
cleaned_up=0

is_running() {
    local pid=$1
    local stat
    if ! kill -0 "${pid}" 2>/dev/null; then
        return 1
    fi
    if [[ -d /proc ]]; then
        { read -r stat < "/proc/${pid}/stat"; } 2>/dev/null || return 1
        stat=${stat##*)}
        if [[ "${stat}" == " Z "* ]]; then
            return 1
        fi
    fi
    return 0
}

stop_nodes() {
    if ((cleaned_up)); then
        return
    fi
    cleaned_up=1

    if ((${#pids[@]} == 0)); then
        return
    fi

    local pid
    for pid in "${pids[@]}"; do
        kill -TERM -- -"${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    done

    local deadline=$((SECONDS + 8))
    while ((SECONDS < deadline)); do
        local alive=0
        for pid in "${pids[@]}"; do
            if is_running "${pid}"; then
                alive=1
                break
            fi
        done
        if ((!alive)); then
            break
        fi
        sleep 0.1
    done

    for pid in "${pids[@]}"; do
        if is_running "${pid}" || kill -0 -- -"${pid}" 2>/dev/null; then
            kill -KILL -- -"${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
        fi
    done

    wait "${pids[@]}" 2>/dev/null || true
}

handle_signal() {
    local signum=$1
    stop_nodes
    exit $((128 + signum))
}

trap stop_nodes EXIT
trap 'handle_signal 2' INT
trap 'handle_signal 15' TERM

setsid ros2 run silksong_capture screen_publisher &
pids+=("$!")

setsid ros2 run silksong_capture evolutionary_agent &
pids+=("$!")

setsid ros2 run silksong_capture game_control --ros-args -p reset_keys:=[f8] &
pids+=("$!")

sleep 0.5

setsid ros2 run silksong_capture episode_manager &
pids+=("$!")

if wait -n "${pids[@]}"; then
    status=0
else
    status=$?
fi

stop_nodes
exit "${status}"
