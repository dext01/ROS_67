from math import pi
from time import monotonic
from uuid import uuid4

import cv2
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_srvs.srv import SetBool

from autorace_67.node import LaneControl


@pytest.mark.parametrize('race_mode', [False, True])
def test_motion_watchdog_and_rearm(race_mode):
    # Isolate test publishers, even in a terminal connected to the robocar.
    prefix = f'/test_{uuid4().hex}'
    args = ['--ros-args']
    if race_mode:
        args.extend(['-p', 'lane_control:race:=true'])
    for topic in ('/cmd_vel', '/scan', '/odom', '/camera/image_raw', '/lane_control/enable',
                  '/lane_control/stage'):
        args.extend(['-r', f'{topic}:={prefix}{topic}'])
    rclpy.init(args=args)
    controller, bench = LaneControl(), Node('sensor_bench')
    executor = SingleThreadedExecutor()
    executor.add_node(controller)
    executor.add_node(bench)
    images = bench.create_publisher(Image, '/camera/image_raw', qos_profile_sensor_data)
    scans = bench.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
    odometry = bench.create_publisher(Odometry, '/odom', qos_profile_sensor_data)
    odom = Odometry(child_frame_id='base_link')
    odom.header.frame_id = 'odom'
    odom.pose.pose.orientation.w = 1.0
    commands = []
    bench.create_subscription(TwistStamped, '/cmd_vel', commands.append, 10)
    enable = bench.create_client(SetBool, '/lane_control/enable')

    img = Image(height=64, width=100, step=300, encoding='bgr8')
    row = bytearray(img.step)
    row[54:66] = bytes([0, 255, 255]) * 4
    row[228:240] = bytes([255]) * 12
    img.data = bytes(row) * img.height
    scan = LaserScan(angle_min=-pi, angle_increment=pi / 180, range_min=0.05,
                     range_max=8.0, ranges=[2.0] * 360)

    def signal(colour):
        frame = np.frombuffer(img.data, dtype=np.uint8).reshape((64, 100, 3)).copy()
        frame[:28] = 0
        cv2.circle(frame, (75, 12), 3, colour, -1)
        img.data = frame.tobytes()

    def send(camera=True, lidar=True, pose=True):
        stamp = bench.get_clock().now().to_msg()
        odom.header.stamp = stamp
        if pose:
            odometry.publish(odom)
        scan.header.stamp = stamp
        if lidar:
            scans.publish(scan)
        if camera:
            img.header.stamp = stamp
            images.publish(img)

    def until(check, stimulus=None):
        deadline = monotonic() + 3
        next_send = 0
        while not check() and monotonic() < deadline:
            if stimulus and monotonic() >= next_send:
                stimulus()
                next_send = monotonic() + 0.04
            executor.spin_once(timeout_sec=0.015)
        assert check()

    def moving():
        return bool(commands) and commands[-1].twist.linear.x > 0

    def stopped():
        return (bool(commands) and commands[-1].twist.linear.x == 0
                and commands[-1].twist.angular.z == 0)

    def arm():
        future = enable.call_async(SetBool.Request(data=True))
        until(future.done, send)
        assert future.result().success
        if race_mode and controller.race.stage in ('waiting_for_light', 'wait_green'):
            signal((0, 0, 255))
            until(lambda: controller.race.start.saw_stop_light, send)
            assert stopped()
            signal((0, 255, 0))
        until(moving, send)

    try:
        until(lambda: enable.service_is_ready() and controller.fault() is None and stopped(), send)
        arm()
        until(lambda: controller.last_reason == 'camera_stale' and stopped(),
              lambda: send(camera=False))
        until(lambda: controller.fault() is None and stopped(), send)
        assert not controller.enabled
        arm()
        scan.ranges[180] = 0.2
        until(lambda: controller.last_reason == 'obstacle' and stopped(), send)
        assert not controller.enabled

        scan.ranges[180] = 2.0
        until(lambda: controller.fault() is None, send)
        arm()
        until(lambda: controller.last_reason == 'scan_stale' and stopped(),
              lambda: send(lidar=False))
        until(lambda: controller.fault() is None, send)
        arm()
        img.data = bytes(img.step * img.height)
        expected = 'camera_obscured' if race_mode else 'lane_lost'
        until(lambda: controller.last_reason == expected and stopped(), send)
        if race_mode:
            img.data = bytes(row) * img.height
            until(lambda: controller.fault() is None, send)
            arm()
            until(lambda: controller.last_reason == 'odom_stale' and stopped(),
                  lambda: send(pose=False))
            assert not controller.enabled
    finally:
        executor.shutdown()
        bench.destroy_node()
        controller.destroy_node()
        rclpy.shutdown()
