from math import pi
from time import monotonic
from uuid import uuid4

from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_srvs.srv import SetBool

from autorace_67.node import LaneControl


def test_motion_watchdog_and_rearm():
    # Isolate test publishers, even in a terminal connected to the robocar.
    prefix = f'/test_{uuid4().hex}'
    args = ['--ros-args']
    for topic in ('/cmd_vel', '/scan', '/camera/image_raw', '/lane_control/enable'):
        args.extend(['-r', f'{topic}:={prefix}{topic}'])
    rclpy.init(args=args)
    controller, bench = LaneControl(), Node('sensor_bench')
    executor = SingleThreadedExecutor()
    executor.add_node(controller)
    executor.add_node(bench)
    images = bench.create_publisher(Image, '/camera/image_raw', qos_profile_sensor_data)
    scans = bench.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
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

    def send(camera=True, lidar=True):
        stamp = bench.get_clock().now().to_msg()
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
        until(lambda: controller.last_reason == 'lane_lost' and stopped(), send)
    finally:
        executor.shutdown()
        bench.destroy_node()
        controller.destroy_node()
        rclpy.shutdown()
