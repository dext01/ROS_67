#!/usr/bin/env bash
# Run only the camera and lidar in a private ROS graph on Orange Pi.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/lyrical/setup.bash
source "$HOME/ardu_ws/install/setup.bash"
source install/setup.bash
camera=/dev/v4l/by-id/usb-Global_Shutter_Camera_Global_Shutter_Camera_01.00.00-video-index0
for device in "$camera" /dev/ttyS0; do
    [[ -r "$device" && -w "$device" ]] || { echo "Unavailable: $device" >&2; exit 1; }
    if fuser "$device" >/dev/null 2>&1; then echo "Busy: $device" >&2; exit 1; fi
done
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=87 OPENBLAS_NUM_THREADS=1
export ROS_LOG_DIR
ROS_LOG_DIR=$(mktemp -d /tmp/robocar-sensors.XXXXXX)
echo "Driver logs: $ROS_LOG_DIR" >&2
exec unshare -Urnim bash -se -- "$camera" <<'DRIVERS'
ip link set lo up
mount -t tmpfs tmpfs /dev/shm
export FASTDDS_BUILTIN_TRANSPORTS=SHM
v4l2-ctl -d "$1" --set-parm=15 >&2
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
timeout -k 5 -s INT 35 ros2 launch sllidar_ros2 sllidar_c1_launch.py \
    serial_port:=/dev/ttyS0 serial_baudrate:=460800 frame_id:=laser_frame \
    scan_mode:=Standard inverted:=false angle_compensate:=true >"$ROS_LOG_DIR/lidar.log" 2>&1 &
pids+=("$!")
timeout -k 5 -s INT 35 ros2 run v4l2_camera v4l2_camera_node --ros-args \
    -r __ns:=/camera -p "video_device:=$1" -p 'image_size:=[640,480]' \
    -p pixel_format:=YUYV -p output_encoding:=rgb8 \
    -p camera_frame_id:=camera_optical_frame >"$ROS_LOG_DIR/camera.log" 2>&1 &
pids+=("$!")
sleep 6
v4l2-ctl -d "$1" --get-parm >&2
timeout -k 3 22 python3 tools/robocar_probe.py --duration 10 --sensors-only
DRIVERS
