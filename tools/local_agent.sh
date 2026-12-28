#!/usr/bin/env bash
set -eo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
export FASTDDS_DEFAULT_PROFILES_FILE="$dir/agent-local.xml"
export FASTRTPS_DEFAULT_PROFILES_FILE="$FASTDDS_DEFAULT_PROFILES_FILE"
# Agent is not an rclpy node. ROS_AUTOMATIC_DISCOVERY_RANGE alone is insufficient.
python3 - "$FASTDDS_DEFAULT_PROFILES_FILE" <<'PY'
import sys, xml.etree.ElementTree as ET
root=ET.parse(sys.argv[1])
def values(name):
    return [n.text for n in root.iter() if n.tag.split('}')[-1]==name]
if (values('address')!=['127.0.0.1'] or values('useBuiltinTransports')!=['false']
        or values('type')!=['UDPv4'] or values('transport_id')!=['local','local']
        or root.find('.//{*}participant').get('is_default_profile')!='true'):
    sys.exit('Unsafe DDS configuration')
PY
exec "$HOME/ardu_ws/install/micro_ros_agent/lib/micro_ros_agent/micro_ros_agent" serial --dev /dev/ttyS3 -b 115200 -v 4
