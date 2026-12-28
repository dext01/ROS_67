#!/usr/bin/env python3
"""Read physical sensor topics and evaluate perception without publishing commands."""

import argparse
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge, CvBridgeError
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan

from autorace_67.control import lane_error, paired_tape_error, scan_fault
from autorace_67.race import Travel
from autorace_67.start import _light


class SensorProbe(Node):
    def __init__(self, params_file=None):
        super().__init__('autorace_67_sensor_probe')
        config_path = (Path(params_file) if params_file else
                       Path(get_package_share_directory('autorace_67')) / 'config' / 'lane.yaml')
        config = yaml.safe_load(config_path.read_text())['lane_control']['ros__parameters']
        self.yellow = tuple(np.array(config[key], dtype=np.uint8)
                            for key in ('yellow_low', 'yellow_high'))
        self.white = tuple(np.array(config[key], dtype=np.uint8)
                           for key in ('white_low', 'white_high'))
        self.width = config.get('lane_width_fraction', 0.58)
        self.tape_horizon = float(config.get('tape_horizon_480', 249.2))
        self.paired_tapes = bool(config.get('paired_tapes', False))
        self.paired_single_fallback = bool(config.get('paired_single_fallback', False))
        self.light_roi = tuple(config.get('light_roi', (0.50, 0.02, 0.99, 0.62)))
        self.bridge = CvBridge()
        cv2.setNumThreads(1)
        self.travel = Travel()
        self.results = {name: {'count': 0, 'first': None, 'last': None}
                        for name in ('camera', 'scan', 'odom', 'imu')}
        self.results['camera']['lane_visible_frames'] = 0
        self.results['odom']['valid_frames'] = 0
        self.create_subscription(Image, '/camera/image_raw', self.camera, 1)
        self.create_subscription(LaserScan, '/scan', self.scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu', self.imu, qos_profile_sensor_data)

    def observe(self, name, message):
        result = self.results[name]
        now = monotonic()
        if result['first'] is None:
            result['first'] = now
        if result['last'] is not None:
            result['max_gap_s'] = max(result.get('max_gap_s', 0), now - result['last'])
        result['last'] = now
        result['count'] += 1
        result['frame_id'] = message.header.frame_id
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        result['age_s'] = round(self.get_clock().now().nanoseconds * 1e-9 - stamp, 4)
        if not 0 <= result['age_s'] <= 0.4:
            result['stale_count'] = result.get('stale_count', 0) + 1
        return result

    def camera(self, message):
        result = self.observe('camera', message)
        result['shape'] = [message.width, message.height]
        result['encoding'] = message.encoding
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            if self.paired_tapes:
                error = paired_tape_error(
                    frame, self.yellow, self.white,
                    single_tape_fallback=self.paired_single_fallback, horizon=self.tape_horizon)
            else:
                error = lane_error(frame, self.yellow, self.white, self.width)
            result['lane_error'] = error
            if error is not None:
                result['lane_visible_frames'] += 1
            result['stop_light'], centre = _light(frame, self.light_roi)
            result['green_light_visible'] = centre is not None
        except (CvBridgeError, cv2.error, ValueError, TypeError) as error:
            result['error'] = str(error)

    def scan(self, message):
        result = self.observe('scan', message)
        result['ranges'] = len(message.ranges)
        result['watchdog'] = scan_fault(message.ranges, message.angle_min + np.pi, message.angle_increment,
                                        message.range_min, message.range_max) or 'clear'

        if result['watchdog'] == 'obstacle':
            angles = message.angle_min + np.pi + np.arange(len(message.ranges)) * message.angle_increment
            ranges = np.asarray(message.ranges)
            front = (np.cos(angles) >= np.cos(np.pi / 6)) & (ranges >= message.range_min)
            distances = np.where(front, ranges, np.inf)
            i = int(distances.argmin())
            if np.isfinite(distances[i]) and distances[i] < result.get('nearest_m', np.inf):
                result['nearest_m'] = float(distances[i])
                result['angle_deg'] = round(float(np.degrees(angles[i]) % 360 + 180) % 360 - 180, 1)
            result['obstacle_count'] = result.get('obstacle_count', 0) + 1
        elif result['watchdog'] != 'clear':
            result['invalid_count'] = result.get('invalid_count', 0) + 1

    def odom(self, message):
        result = self.observe('odom', message)
        if self.travel.update(message):
            result['valid_frames'] += 1
            result['speed_mps'] = self.travel.speed
            result['distance_m'] = self.travel.distance

    def imu(self, message):
        self.observe('imu', message)

    def report(self, required):
        faults = []
        now = monotonic()
        for name in required:
            stream = self.results[name]
            if stream['count'] < 2:
                faults.append(name + '_missing')
            elif (stream.get('max_gap_s', 0) > 0.4 or now - stream['last'] > 0.4
                  or stream.get('stale_count', 0)):
                faults.append(name + '_stale')
            if stream.get('obstacle_count'):
                faults.append(name + '_obstacle')
            if 'error' in stream or stream.get('invalid_count', 0):
                faults.append(name + '_invalid')
            if name == 'odom' and stream['valid_frames'] < stream['count']:
                faults.append('odom_invalid')

        for result in self.results.values():
            first = result.pop('first')
            last = result.pop('last')
            result['hz'] = round((result['count'] - 1) / (last - first), 2) \
                if result['count'] > 1 and last > first else None
        print(json.dumps(dict(self.results, faults=faults), indent=2, allow_nan=False))
        return 1 if faults else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=10.0)
    parser.add_argument('--sensors-only', action='store_true',
                        help='Only require the camera and lidar, without a flight controller')
    parser.add_argument('--params-file', default=None,
                        help='Optional YAML parameter file (e.g. robocar10.yaml)')
    args = parser.parse_args()
    rclpy.init()
    probe = SensorProbe(params_file=args.params_file)
    try:
        deadline = monotonic() + args.duration
        while rclpy.ok() and monotonic() < deadline:
            rclpy.spin_once(probe, timeout_sec=0.1)
        required = ('camera', 'scan') if args.sensors_only else tuple(probe.results)
        return probe.report(required)
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
