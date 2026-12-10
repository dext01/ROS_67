from math import isfinite

from cv_bridge import CvBridge, CvBridgeError
import cv2
from geometry_msgs.msg import TwistStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from std_srvs.srv import SetBool

from autorace_67.control import lane_error, scan_fault, velocity


class LaneControl(Node):
    def __init__(self):
        super().__init__('lane_control')
        self.bridge = CvBridge()
        self.yellow = self.colour('yellow', [15, 85, 95], [40, 255, 255])
        self.white = self.colour('white', [0, 0, 165], [179, 62, 255])
        self.width = self.declare_parameter('lane_width_fraction', 0.58).value
        self.kp = self.declare_parameter('kp', 1.4).value
        self.kd = self.declare_parameter('kd', 0.05).value
        self.speed = self.declare_parameter('target_speed', 0.14).value
        self.max_turn = self.declare_parameter('max_turn', 1.0).value
        if not (0 < self.width < 1 and 0 < self.speed <= 0.3 and 0 < self.max_turn <= 2
                and all(isfinite(x) and x >= 0 for x in (self.kp, self.kd))):
            raise ValueError('Invalid lane controller parameters')
        self.enabled = False
        self.image_ns = self.scan_ns = None
        self.error = None
        self.derivative = 0.0
        self.scan_reason = 'scan_missing'
        self.last_reason = None
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 1)
        self.create_subscription(Image, '/camera/image_raw', self.image, qos)
        self.create_subscription(LaserScan, '/scan', self.scan, qos)
        self.create_service(SetBool, '~/enable', self.enable)
        self.create_timer(0.05, self.tick)

    def colour(self, name, low, high):
        limits = []
        for suffix, default in [('low', low), ('high', high)]:
            v = self.declare_parameter(f'{name}_{suffix}', default).value
            if len(v) != 3 or any(not 0 <= x <= cap for x, cap in zip(v, (179, 255, 255))):
                raise ValueError(f'Invalid {name}_{suffix}')
            limits.append(np.array(v, dtype=np.uint8))
        if np.any(limits[0] > limits[1]):
            raise ValueError(f'Inverted {name} HSV range')
        return limits

    def image(self, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            error = lane_error(frame, self.yellow, self.white, self.width)
        except (CvBridgeError, cv2.error, ValueError, TypeError):
            error = None
        self.derivative = 0.0
        if error is not None and self.error is not None and self.image_ns is not None:
            dt = (stamp - self.image_ns) * 1e-9
            if 0.01 <= dt <= 0.4:
                self.derivative = (error - self.error) / dt
        self.image_ns, self.error = stamp, error
        self.stop_on_fault()

    def scan(self, msg):
        self.scan_ns = Time.from_msg(msg.header.stamp).nanoseconds
        self.scan_reason = scan_fault(msg.ranges, msg.angle_min, msg.angle_increment,
                                      msg.range_min, msg.range_max)
        self.stop_on_fault()

    def fault(self):
        now = self.get_clock().now().nanoseconds
        for stamp, reason in [(self.image_ns, 'camera'), (self.scan_ns, 'scan')]:
            if stamp is None:
                return reason + '_missing'
            if stamp <= 0 or not 0 <= now - stamp <= 400_000_000:
                return reason + '_stale'
        return self.scan_reason or ('lane_lost' if self.error is None else None)

    def publish(self, linear=0.0, angular=0.0):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = linear, angular
        self.pub.publish(msg)

    def stop(self, reason):
        self.enabled = False
        self.publish()
        if self.last_reason != reason:
            self.get_logger().info(f'STOP {reason}')
            self.last_reason = reason

    def stop_on_fault(self):
        if self.enabled:
            reason = self.fault()
            if reason:
                self.stop(reason)

    def enable(self, req, res):
        if not req.data:
            self.stop('operator')
            res.success, res.message = True, 'stopped'
        else:
            reason = self.fault()
            if reason:
                self.stop(reason)
            else:
                self.enabled = True
                self.last_reason = None
            res.success, res.message = self.enabled, reason or 'enabled'
        return res

    def tick(self):
        reason = self.fault()
        if reason or not self.enabled:
            self.stop(reason or self.last_reason or 'waiting_for_enable')
            return
        self.publish(*velocity(self.error, self.derivative, self.kp, self.kd,
                               self.speed, self.max_turn))


def main():
    rclpy.init()
    node = LaneControl()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish()
        node.destroy_node()
        rclpy.try_shutdown()
