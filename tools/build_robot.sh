#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source /opt/ros/lyrical/setup.bash
source "$HOME/ardu_ws/install/setup.bash"
for p in micro_ros_agent ardupilot_msgs robocar_runtime robocar_description v4l2_camera sllidar_ros2; do
    ros2 pkg prefix "$p" >/dev/null
done
command -v tmux >/dev/null
python3 -c 'from ardupilot_msgs.srv import ArmMotors, ModeSwitch
assert hasattr(ArmMotors.Response(), "result") and hasattr(ModeSwitch.Response(), "status")'
if tmux -L ros67 has-session -t robocar 2>/dev/null; then
    echo "Сначала остановите прежнюю сессию." >&2
    exit 1
fi
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=87 OPENBLAS_NUM_THREADS=1
colcon build --packages-select autorace_67 --executor sequential
source install/setup.bash
unshare -Urnim bash -se <<'NS'
ip link set lo up
mount -t tmpfs tmpfs /dev/shm
export FASTDDS_BUILTIN_TRANSPORTS=SHM
colcon test --packages-select autorace_67 --return-code-on-test-failure
colcon test-result --verbose
PYTHONPATH="$PWD/tools:$PYTHONPATH" python3 -m pytest -q tools/test
NS
source install/setup.bash
test -f "$(ros2 pkg prefix --share autorace_67)/config/robocar10.yaml"
python3 tools/prepare_sprint.py "$root/sprint_overlay/robocar_runtime"
PYTHONPATH="$root/sprint_overlay:$PYTHONPATH" python3 -c 'from robocar_runtime.runtime import Runtime; assert hasattr(Runtime,"on_track_stage")'
PYTHONPATH="$root/sprint_overlay:$PYTHONPATH" python3 tools/check_sprint.py
link="$HOME/robocar10-releases/current"
if [[ -e "$link" && ! -L "$link" ]]; then echo "Занят путь $link" >&2; exit 1; fi
ln -s "$root" "$root/.active"
mv -Tf "$root/.active" "$link"
