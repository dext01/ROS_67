from math import asin, isfinite, pi, radians

from cv_bridge import CvBridge, CvBridgeError
import cv2
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import String
from std_srvs.srv import SetBool

from autorace_67.control import GroundLane, construction_obstacle, lane_error, scan_fault, velocity
from autorace_67.end import EndSection
from autorace_67.middle import MiddleSection, Scan
from autorace_67.race import Race, Travel
from autorace_67.start import StartSection


class LaneControl(Node):
    def __init__(self):
        super().__init__('lane_control')
        self.bridge = CvBridge()
        cv2.setNumThreads(1)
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
        self.race_mode = self.declare_parameter('race', False).value
        self.scan_yaw = self.declare_parameter(
            'scan_yaw', pi if self.get_parameter('use_sim_time').value else 0.0).value
        if not isfinite(self.scan_yaw):
            raise ValueError('Invalid scan yaw')
        self.camera_pitch = self.declare_parameter('camera_pitch_deg', 11.4591559).value
        self.camera_x = self.declare_parameter('camera_x', 0.065).value
        self.ground_lane = (
            GroundLane(radians(self.camera_pitch), self.camera_x)
            if self.declare_parameter('ground_lane', self.get_parameter('use_sim_time').value).value
            else None
        )
        self.imu_pitch = None
        self.race = None
        self.travel = Travel()
        self.frame_valid = False
        self.odom_ns = None
        self.last_scan = None
        self.race_command = (0.0, 0.0)
        if self.race_mode:
            self.race = Race(
                StartSection(light_roi=self.declare_parameter(
                    'light_roi', [0.26, 0.33, 0.37, 0.43]
                    if self.get_parameter('use_sim_time').value else [0.50, 0.02, 0.99, 0.62]).value,
                    sprint_mps=self.declare_parameter('sprint_mps', 0.26).value,
                    brake_lead_m=self.declare_parameter('brake_lead_m', 0.08).value),
                MiddleSection(camera_pitch_deg=self.camera_pitch,
                    camera_x=self.camera_x,
                    scan_x=self.declare_parameter('scan_x', -0.13).value,
                    construction_slots=self.declare_parameter(
                        'construction_slots', [-1.23, -0.74, -0.25]).value
                    if self.get_parameter('use_sim_time').value else ()),
                EndSection(stop_line_y=self.declare_parameter('stop_line_y', 0.63).value,
                           finish_y=self.declare_parameter('finish_y', 0.56).value,
                           finish_min_m=self.declare_parameter('finish_min_m', 0.85).value,
                           finish_roll_m=self.declare_parameter('finish_roll_m', 0.40).value),
                construction_after_m=self.declare_parameter('construction_after_m', 7.8).value,
                construction_lateral_m=self.declare_parameter('construction_lateral_m', 3.46).value)
            self.stage_pub = self.create_publisher(String, '~/stage', 10)
            self.reported_stage = None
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
        if self.ground_lane:
            self.create_subscription(Imu, '/imu', self.imu, qos)
        if self.race_mode:
            self.create_subscription(Odometry, '/odom', self.odom, qos)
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
        if self.race_mode and self.image_ns is not None and stamp <= self.image_ns:
            self.stop('camera_stamp')
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.frame_valid = (frame.size > 0 and (not self.race_mode or
                                cv2.meanStdDev(frame)[1].max() > 2.0))
            pitch = 0.0
            if self.imu_pitch and abs(stamp - self.imu_pitch[0]) <= 200_000_000:
                pitch = self.imu_pitch[1]
            error = (self.ground_lane.error(frame, self.yellow, self.white, pitch) if self.ground_lane
                     else lane_error(frame, self.yellow, self.white, self.width))
        except (CvBridgeError, cv2.error, ValueError, TypeError):
            self.frame_valid = False
            error = None
        self.derivative = 0.0
        if error is not None and self.error is not None and self.image_ns is not None:
            dt = (stamp - self.image_ns) * 1e-9
            if 0.01 <= dt <= 0.4:
                self.derivative = (error - self.error) / dt
        self.image_ns, self.error = stamp, error
        self.stop_on_fault()
        if self.race_mode and self.enabled:
            lane = self.steer(self.speed) if error is not None else None
            previous = self.race_command
            self.race_command = self.race.step(frame, self.last_scan, self.travel,
                                               stamp * 1e-9, lane, self.steer, self.scan_yaw)
            v, w = self.race_command
            if not (isfinite(v) and isfinite(w) and abs(v) <= 0.30 and abs(w) <= 2.0):
                self.stop('invalid_command')
            elif self.race_command == (0.0, 0.0) and previous != self.race_command:
                self.publish()
            self.stop_on_fault()

    def steer(self, speed):
        return velocity(self.error, self.derivative, self.kp, self.kd, speed, self.max_turn)

    def imu(self, msg):
        q = msg.orientation
        norm = q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2
        if msg.orientation_covariance[0] == -1 or not 0.98 < norm < 1.02:
            self.imu_pitch = None
            return
        value = 2 * (q.w * q.y - q.x * q.z) / norm
        pitch = asin(max(-1.0, min(1.0, value)))
        self.imu_pitch = (Time.from_msg(msg.header.stamp).nanoseconds,
                          max(-0.18, min(0.18, pitch)))

    def odom(self, msg):
        if self.travel.update(msg):
            self.odom_ns = Time.from_msg(msg.header.stamp).nanoseconds
        else:
            self.odom_ns = None
        self.stop_on_fault()

    def scan(self, msg):
        self.last_scan = msg
        self.scan_ns = Time.from_msg(msg.header.stamp).nanoseconds
        self.scan_reason = scan_fault(msg.ranges, msg.angle_min + self.scan_yaw, msg.angle_increment,
                                      msg.range_min, msg.range_max)
        self.stop_on_fault()

    def fault(self):
        now = self.get_clock().now().nanoseconds
        sensors = [(self.image_ns, 'camera'), (self.scan_ns, 'scan')]
        if self.race_mode:
            sensors.append((self.odom_ns, 'odom'))
        for stamp, reason in sensors:
            if stamp is None:
                return reason + '_missing'
            tolerance = 50_000_000 if self.get_parameter('use_sim_time').value else 0
            if stamp <= 0 or not -tolerance <= now - stamp <= 400_000_000:
                return reason + '_stale'
        if self.scan_reason and self.scan_reason != 'obstacle':
            return self.scan_reason
        simulation_manoeuvre = (
            self.race_mode and self.race.middle.road_localized
            and self.race.stage in ('construction_bypass', 'construction_shift',
                                    'construction_search')
        )
        if simulation_manoeuvre:
            scan = self.last_scan
            clearance = Scan(scan.ranges, scan.angle_min + self.scan_yaw,
                             scan.angle_increment, self.race.middle.scan_x)
            if construction_obstacle(clearance.xy, *self.race_command):
                return 'obstacle'
        elif self.scan_reason:
            return self.scan_reason
        if self.race_mode:
            if not self.frame_valid:
                return 'camera_obscured'
            if self.race_command[0] < 0:
                scan = self.last_scan
                reason = scan_fault(scan.ranges, scan.angle_min + self.scan_yaw + np.pi, scan.angle_increment,
                                    scan.range_min, scan.range_max)
                if reason:
                    return 'rear_' + reason
            return None
        return 'lane_lost' if self.error is None else None

    def publish(self, linear=0.0, angular=0.0):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = linear, angular
        self.pub.publish(msg)

    def stop(self, reason):
        self.race_command = (0.0, 0.0)
        self.enabled = False
        self.publish()
        if self.last_reason != reason:
            if reason.endswith('_stale'):
                stamp = {'camera_stale': self.image_ns, 'scan_stale': self.scan_ns,
                         'odom_stale': self.odom_ns}[reason]
                age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
                self.get_logger().info(f'STOP {reason} (age {age:.3f} s)')
            else:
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
        if self.race_mode:
            stage = self.race.stage if self.enabled else (self.last_reason or 'disarmed')
            self.stage_pub.publish(String(data=stage))
            if stage != self.reported_stage:
                self.get_logger().info(f'Race: {stage}')
                self.reported_stage = stage
        reason = self.fault()
        if reason or not self.enabled:
            self.stop(reason or self.last_reason or 'waiting_for_enable')
            return
        command = self.race_command if self.race_mode else self.steer(self.speed)
        self.publish(*command)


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
