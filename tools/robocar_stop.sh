#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/lyrical/setup.bash
source "$HOME/ardu_ws/install/setup.bash"
source install/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-23}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python3 tools/stop_confirm.py
