FROM docker.io/ros:jazzy

ENV PYTHONUNBUFFERED=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libx11-6 \
        libxrandr2 \
        python3-colcon-common-extensions \
        python3-numpy \
        python3-opencv \
        python3-pip \
        python3-pynput \
        ros-jazzy-ament-index-python \
        ros-jazzy-cv-bridge \
        ros-jazzy-rclpy \
        ros-jazzy-rqt-image-view \
        ros-jazzy-sensor-msgs \
        ros-jazzy-std-msgs \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages --no-cache-dir mss

WORKDIR /workspace/project
COPY ./silksong_ws/ .

RUN /bin/bash -c "set -eo pipefail; source /opt/ros/jazzy/setup.bash && colcon build --packages-select silksong_capture"

COPY --chmod=555 ./entrypoint.sh /workspace/entrypoint.sh

ENTRYPOINT ["/workspace/entrypoint.sh"]
