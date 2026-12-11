"""Compare frame timestamps on Gazebo Transport and ROS 2."""

import argparse
from collections import defaultdict
import json
from statistics import median
from time import monotonic

from gz.msgs.image_pb2 import Image as GazeboImage
from gz.transport import Node as GazeboNode
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def intervals(stamps):
    gaps = [current - previous for previous, current in zip(stamps, stamps[1:])]
    return {
        'frames': len(stamps),
        'median_gap_s': round(median(gaps), 3) if gaps else None,
        'max_gap_s': round(max(gaps), 3) if gaps else None,
        'gaps_over_0_4_s': sum(gap > 0.4 for gap in gaps),
        'duration_sim_s': round(stamps[-1] - stamps[0], 3) if gaps else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=22.0,
                        help='Wall time over which to sample')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')

    received = defaultdict(list)
    warmup_end = monotonic() + 2.0

    def observe(source, seconds, nanoseconds):
        if monotonic() >= warmup_end:
            received[source].append(seconds + nanoseconds * 1e-9)

    def gazebo_frame(message):
        stamp = message.header.stamp
        observe('gazebo', stamp.sec, stamp.nsec)

    def ros_frame(message):
        stamp = message.header.stamp
        observe('ros', stamp.sec, stamp.nanosec)

    gazebo = GazeboNode()
    gazebo.subscribe(GazeboImage, '/robocar/rgb', gazebo_frame)
    rclpy.init()
    node = rclpy.create_node('camera_timing')
    node.create_subscription(
        Image, '/camera/image_raw', ros_frame,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
    )
    try:
        deadline = warmup_end + args.seconds
        while monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        gazebo.unsubscribe('/robocar/rgb')
        node.destroy_node()
        rclpy.shutdown()

    result = {source: intervals(received[source]) for source in ('gazebo', 'ros')}
    print(json.dumps(result, indent=2))
    return 0 if all(x['frames'] > 1 for x in result.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
