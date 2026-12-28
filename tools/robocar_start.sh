#!/usr/bin/env bash
set -eo pipefail
tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
robot_root=$(cd -- "$tools_dir/.." && pwd)

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-23}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OPENBLAS_NUM_THREADS=1
source /opt/ros/lyrical/setup.bash
source "$HOME/ardu_ws/install/setup.bash"
if [[ -f "$robot_root/install/setup.bash" ]]; then
    source "$robot_root/install/setup.bash"
fi

verified_ekf=false
race_mode=true
record_bag=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --verified-ekf) verified_ekf=true ;;
        --lane-only) race_mode=false ;;
        --record-bag) record_bag=true ;;
        *)
            printf 'Usage: %s [--verified-ekf] [--lane-only] [--record-bag]\n' "$0" >&2
            exit 2
            ;;
    esac
    shift
done

camera_device=/dev/v4l/by-id/usb-Global_Shutter_Camera_Global_Shutter_Camera_01.00.00-video-index0
if [[ ! -e "$camera_device" ]]; then
    echo "Камера №10 недоступна" >&2; exit 1
fi

for device in /dev/ttyS0 /dev/ttyS3 "$camera_device"; do
    if fuser "$device" >/dev/null 2>&1; then echo "Занято $device" >&2; exit 1; fi
    if [[ ! -r $device || ! -w $device ]]; then
        printf 'Sensor interface unavailable: %s\n' "$device" >&2
        exit 1
    fi
done

for package in micro_ros_agent sllidar_ros2 v4l2_camera autorace_67; do
    ros2 pkg prefix "$package" >/dev/null
done
if $verified_ekf; then
    ros2 pkg prefix robocar_runtime >/dev/null
fi

session=robocar
if tmux -L ros67 has-session -t "$session" 2>/dev/null; then
    printf 'Session already running. Attach with: tmux -L ros67 attach -t robocar\n'
    exit 1
fi

params_file="$(ros2 pkg prefix --share autorace_67)/config/robocar10.yaml"
if [[ ! -f "$params_file" ]]; then
    params_file="$robot_root/src/autorace_67/config/robocar10.yaml"
fi

env_prefix="export ROS_DOMAIN_ID=$ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST OPENBLAS_NUM_THREADS=1; source /opt/ros/lyrical/setup.bash; source $HOME/ardu_ws/install/setup.bash; [[ -f $robot_root/install/setup.bash ]] && source $robot_root/install/setup.bash"

start_window() {
    local name=$1
    shift
    local cmd="$*"
    tmux -L ros67 new-window -d -t "$session" -n "$name" bash -lc "set -e; $env_prefix; $cmd"
    tmux -L ros67 set-window-option -t "$session:$name" automatic-rename off
}

tmux -L ros67 new-session -d -s "$session" -n agent \
    "bash -lc '$env_prefix; exec bash $tools_dir/local_agent.sh'"
tmux -L ros67 set-option -t "$session" remain-on-exit on
tmux -L ros67 set-window-option -t "$session:agent" automatic-rename off
trap 'tmux -L ros67 kill-session -t "$session" 2>/dev/null || true' ERR

start_window lidar "ros2 launch sllidar_ros2 sllidar_c1_launch.py serial_port:=/dev/ttyS0 serial_baudrate:=460800 frame_id:=laser_frame scan_mode:=Standard inverted:=false angle_compensate:=true"
start_window camera "ros2 run v4l2_camera v4l2_camera_node --ros-args -r __ns:=/camera -p video_device:=$camera_device -p image_size:='[640,480]' -p time_per_frame:='[1,15]' -p pixel_format:=YUYV -p output_encoding:=rgb8 -p camera_frame_id:=camera_optical_frame"

# Запись заезда: rosbag (лидар, одометрия, команды, статус, этапы, диагностика) и кадры
# камеры в JPEG рядом с ним. Кадры пишет сам контроллер из уже принятого кадра, поэтому
# второй подписчик на 900-килобайтные сообщения камеры не появляется.
mkdir -p "$HOME/robocar_logs/blackbox"
bag_dir=""
record_args="blackbox_dir:=$HOME/robocar_logs/blackbox"
if $record_bag; then
    bag_dir="$HOME/robocar_logs/run_$(date +%Y%m%d_%H%M%S)"
    record_args="$record_args record_dir:=${bag_dir}_camera record_fps:=10.0"
fi

if $verified_ekf; then
    runtime_env=""
    if $race_mode && [[ -f "$robot_root/sprint_overlay/robocar_runtime/runtime.py" ]]; then
        runtime_env="export PYTHONPATH=$robot_root/sprint_overlay:\$PYTHONPATH;"
    fi
    start_window runtime "$runtime_env ros2 launch robocar_runtime bringup.launch.py ap_estimator_verified:=true"
    start_window controller "ros2 launch autorace_67 robocar_lane.launch.py race:=$race_mode sim:=false use_sim_time:=false rviz:=false scan_yaw:=3.141592653589793 params_file:=$params_file $record_args"
else
    start_window description "ros2 launch robocar_description description.launch.py use_sim_time:=false"
fi

if $record_bag; then
    tmux -L ros67 set-environment -t "$session" ROBOCAR_BAG_PATH "$bag_dir"
    tmux -L ros67 set-environment -t "$session" ROBOCAR_CAMERA_PATH "${bag_dir}_camera"
    start_window bag "ros2 bag record -o $bag_dir --topics /scan /odom /cmd_vel /ap/cmd_vel /ap/status /lane_control/stage /lane_control/diag /lane_control/stop_detail /lane_control/fault"
fi

printf 'Robocar stack started (verified_ekf=%s, race=%s, bag=%s). Drive remains disabled until Start.\n' \
    "$verified_ekf" "$race_mode" "$record_bag"
