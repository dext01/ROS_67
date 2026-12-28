from time import monotonic
from math import asin, cos, isfinite, pi, radians
import json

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
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger

from autorace_67.control import (GroundLane, construction_obstacle, lane_error,
                                 paired_tape_error, scan_fault, slalom_scan_fault, velocity)
from autorace_67.end import EndSection
from autorace_67.middle import MiddleSection, Scan
from autorace_67.race import Race, Travel
from autorace_67.reasons import describe
from autorace_67.motionwatch import MotionWatch
from autorace_67.recorder import FrameRecorder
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
        self.start_pitch = None
        self.fixed_horizon = None
        self.race_mode = self.declare_parameter('race', False).value
        self.scan_yaw = self.declare_parameter('scan_yaw', pi).value
        if not isfinite(self.scan_yaw):
            raise ValueError('Invalid scan yaw')
        self.camera_pitch = self.declare_parameter('camera_pitch_deg', 11.4591559).value
        self.camera_x = self.declare_parameter('camera_x', 0.065).value
        self.ground_lane = (
            GroundLane(radians(self.camera_pitch), self.camera_x)
            if self.declare_parameter('ground_lane', self.get_parameter('use_sim_time').value).value
            else None
        )
        self.paired_tapes = self.declare_parameter('paired_tapes', False).value
        self.paired_single_fallback = self.declare_parameter('paired_single_fallback', False).value
        self.tape_horizon = self.declare_parameter('tape_horizon_480', 249.2).value
        self.lane_lost_frames = int(self.declare_parameter('lane_lost_frames', 1).value)
        if self.lane_lost_frames < 1:
            raise ValueError('Invalid lane_lost_frames')
        self.manage_runtime = self.declare_parameter('manage_runtime', False).value
        self.operator_timeout_s = float(self.declare_parameter('operator_timeout_s', 0.45).value)
        self.max_linear_mps = float(self.declare_parameter('max_linear_mps', 0.10).value)
        self.max_angular_rps = float(self.declare_parameter('max_angular_rps', 0.30).value)
        if not (0.1 <= self.operator_timeout_s <= 5.0 and 0 < self.max_linear_mps <= 0.30
                and 0 < self.max_angular_rps <= 2.0):
            raise ValueError('Invalid runtime safety limits')
        self.imu_pitch = None
        self.bibika = self.declare_parameter('bibika_track', False).value and self.race_mode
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
                    brake_lead_m=self.declare_parameter('brake_lead_m', 0.08).value,
                    zone_start_m=self.declare_parameter('zone_start_m', 2.54).value,
                    zone_end_m=self.declare_parameter('zone_end_m', 2.90).value,
                    visual_brake=self.declare_parameter('visual_brake', False).value,
                    stop_frames=self.declare_parameter('stop_frames', 1).value),
                MiddleSection(camera_pitch_deg=self.camera_pitch,
                    camera_x=self.camera_x,
                    scan_x=self.declare_parameter('scan_x', -0.13).value,
                    parking_dividers=self.declare_parameter('parking_dividers', False).value,
                    construction_slots=self.declare_parameter(
                        'construction_slots', [-1.23, -0.74, -0.25]).value
                    if self.declare_parameter('lidar_construction',
                                              self.get_parameter('use_sim_time').value).value else ()),
                EndSection(gate_bar_check=self.declare_parameter('gate_bar_check', False).value,
                           stop_line_y=self.declare_parameter('stop_line_y', 0.63).value,
                           finish_y=self.declare_parameter('finish_y', 0.56).value,
                           finish_min_m=self.declare_parameter('finish_min_m', 0.85).value,
                           finish_roll_m=self.declare_parameter('finish_roll_m', 0.48).value),
                parking_timeout_s=self.declare_parameter('parking_timeout_s', 25.).value,
                construction_after_m=self.declare_parameter('construction_after_m', 7.8).value,
                construction_lateral_m=self.declare_parameter('construction_lateral_m', 3.46).value)
            if self.bibika:
                from pathlib import Path
                import yaml
                from ament_index_python.packages import get_package_share_directory
                from .bibika import TrackMission
                if not self.manage_runtime or self.get_parameter('use_sim_time').value:
                    raise ValueError('bibika_track requires real managed runtime')
                path = Path(get_package_share_directory('autorace_67')) / 'config/bibika10.yaml'
                cfg = yaml.safe_load(path.read_text())
                cfg['speed_sprint'] = self.get_parameter('sprint_mps').value
                self.race.start.track_signal = True
                # Сторона светофора: в аудитории слева, в регламенте написано «справа».
                side = self.declare_parameter('light_side', 'left').value
                if side not in ('left', 'right', 'both'):
                    raise ValueError('light_side must be left, right or both')
                self.race.start.signal_side = side
                if not cfg.get('auto_start_pitch') and 'fixed_start_horizon_px' in cfg:
                    self.fixed_horizon = float(cfg['fixed_start_horizon_px'])
                    if not 150 <= self.fixed_horizon <= 255:
                        raise ValueError('invalid fixed camera horizon')
                    cfg['park_horizon_px'] = self.fixed_horizon
                self.race = TrackMission(cfg, self.race.start)
                from .roadmap import projection
                self.road_maps = projection(cfg)
                if cfg.get('auto_start_pitch', False):
                    from .start_pitch import StartPitch
                    if not cfg.get('park_lens'):
                        raise ValueError('auto_start_pitch requires calibrated lens')
                    self.start_pitch = StartPitch(cfg)
            self.stage_pub = self.create_publisher(String, '~/stage', 10)
            self.reported_stage = None
            # Первичная причина остановки и состояние миссии для записи и пульта.
            self.detail_pub = self.create_publisher(String, '~/stop_detail', 10)
            self.diag_pub = self.create_publisher(String, '~/diag', 10)
        self.diag_tick = 0
        self.stop_detail = None
        self.record_until_ns = 0
        self.ap_command = None
        self.ap_command_ns = None
        self.motion = MotionWatch()
        self.recorder = FrameRecorder(
            self.declare_parameter('record_dir', '').value,
            fps=self.declare_parameter('record_fps', 10.0).value,
            log=self.get_logger().warning)
        # Последние секунды перед остановкой. Каталог задаёт robocar_start.sh, в тестах пусто.
        self.blackbox_dir = self.declare_parameter('blackbox_dir', '').value
        self.enabled = False
        self.drive_active = False
        self.resume_state = 'idle'
        self.resume_future = None
        self.operator_seen = None
        self.attempt_used = False
        self.service_deadline = None
        self.ap_status = None
        self.ap_status_ns = None
        self.mode_client = None
        self.runtime_enable_client = None
        self.mode_switch_type = None
        self.image_ns = self.scan_ns = None
        self.error = None
        self.lane_lost_count = 0
        self.derivative = 0.0
        self.scan_reason = 'scan_missing'
        self.last_reason = None
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 1)
        # V4L2 on Robocar 10 offers RELIABLE. Gazebo also supports best-effort bridges.
        camera_reliable = self.declare_parameter(
            'camera_reliable', not self.get_parameter('use_sim_time').value).value
        self.create_subscription(Image, '/camera/image_raw', self.image,
                                 1 if camera_reliable else qos)
        self.create_subscription(LaserScan, '/scan', self.scan, qos)
        if self.ground_lane:
            self.create_subscription(Imu, '/imu', self.imu, qos)
        if self.race_mode:
            self.create_subscription(Odometry, '/odom', self.odom, qos)
        if self.manage_runtime:
            from ardupilot_msgs.msg import Status
            from ardupilot_msgs.srv import ModeSwitch
            self.fault_pub = self.create_publisher(String, '~/fault', 10)
            self.create_subscription(Bool, '/robocar/operator_present', self.operator, 1)
            self.create_service(Trigger, '~/check_inputs', self.check_inputs)
            self.mode_switch_type = ModeSwitch
            self.create_subscription(Status, '/ap/status', self.ap_status_cb, qos)
            # Только для диагностики: что runtime на самом деле выдал автопилоту.
            self.create_subscription(TwistStamped, '/ap/cmd_vel', self.ap_command_cb, qos)
            self.mode_client = self.create_client(ModeSwitch, '/ap/mode_switch')
            self.runtime_enable_client = self.create_client(SetBool, '/robocar/enable_control')
        self.create_service(SetBool, '~/enable', self.enable)
        self.create_timer(0.05, self.tick)

    def operator(self, msg):
        self.operator_seen = monotonic() if msg.data else None
        if not msg.data and self.enabled:
            self.stop('operator')

    def pitch_fault(self):
        cal = getattr(self, 'start_pitch', None)
        if cal is not None and not cal.locked:
            if self.travel.speed > .025 or not cal.ready(self.get_clock().now().nanoseconds*1e-9):
                return 'camera_pitch'
        return None

    def lock_pitch(self):
        cal = self.start_pitch
        if cal is None or cal.locked:
            return
        from .roadmap import projection
        # Build both consumers from the same snapshot. The mission constructs
        # ParkingTarget only when the light sequence completes.
        cfg = dict(self.race.cfg, park_horizon_px=cal.value)
        maps = projection(cfg)
        self.race.cfg = cfg
        self.road_maps = maps
        cal.locked = True
        self.get_logger().info('AutoPitch ' + json.dumps(cal.status(self.image_ns*1e-9)))

    def check_inputs(self, req, res):
        reason = self.fault() or LaneControl.pitch_fault(self)
        if self.attempt_used:
            reason = 'restart_stack_required'
        res.success = reason is None
        res.message = reason or 'ready'
        return res

    def operator_fault(self):
        timeout = getattr(self, 'operator_timeout_s', 0.45)
        if self.operator_seen is None or monotonic() - self.operator_seen > timeout:
            return 'operator_timeout'
        now = self.get_clock().now().nanoseconds
        if self.ap_status_ns is None or not 0 <= now - self.ap_status_ns <= 1_250_000_000:
            return 'ap_status_stale'
        ap = self.ap_status
        if (not ap.armed or not ap.flying or ap.failsafe or ap.mode not in (4, 15)
                or (self.drive_active and ap.mode != 15)):
            return 'autopilot_not_ready'
        return None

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
            raw_frame = frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.frame_valid = (frame.size > 0 and (not self.race_mode or
                                cv2.meanStdDev(frame)[1].max() > 2.0))
            pitch = 0.0
            if self.imu_pitch and abs(stamp - self.imu_pitch[0]) <= 200_000_000:
                pitch = self.imu_pitch[1]
            if getattr(self,'bibika',False):
                from .vision_track import detect_lane_road, start_corridor
                if frame.shape != (480,640,3):
                    raise ValueError('expected VGA BGR')
                cal = getattr(self, 'start_pitch', None)
                if cal is not None and not self.attempt_used and not self.enabled:
                    still = (self.frame_valid and self.odom_ns is not None and
                             abs(stamp-self.odom_ns) <= 300_000_000 and self.travel.speed <= .025)
                    cal.observe(raw_frame, stamp*1e-9, still)
                from .roadmap import view
                frame = view(raw_frame, getattr(self, 'road_maps', None), self.race.stage)
                error = detect_lane_road(frame, self.race.cfg,
                    straight_mode=self.race.stage in ('wait_green','SPRINT_STRIPES'))[0]
                if error is None:
                    error = paired_tape_error(frame, self.yellow, self.white,
                        single_tape_fallback=self.paired_single_fallback, horizon=self.tape_horizon)
                # Only while staging. Both edges can disappear over the brake bars.
                if self.race.stage == 'wait_green' and not start_corridor(frame):
                    error = None
            elif self.paired_tapes:
                error = paired_tape_error(
                    frame, self.yellow, self.white,
                    single_tape_fallback=self.paired_single_fallback, horizon=self.tape_horizon)
            elif self.ground_lane:
                error = self.ground_lane.error(frame, self.yellow, self.white, pitch)
            else:
                error = lane_error(frame, self.yellow, self.white, self.width)
        except (CvBridgeError, cv2.error, ValueError, TypeError):
            self.frame_valid = False
            error = None
        self.derivative = 0.0
        if error is not None and self.error is not None and self.image_ns is not None:
            dt = (stamp - self.image_ns) * 1e-9
            if 0.01 <= dt <= 0.4:
                self.derivative = (error - self.error) / dt
        self.lane_lost_count = self.lane_lost_count + 1 if error is None else 0
        self.image_ns, self.error = stamp, error
        self.stop_on_fault()
        if self.race_mode and self.enabled:
            lane = self.steer(self.speed) if error is not None else None
            previous = self.race_command
            try:
                if getattr(self,'bibika',False):
                    self.race.mode = self.ap_status.mode
                    self.race_command = self.race.step(
                        frame, self.last_scan, self.travel, stamp * 1e-9, lane,
                        self.steer, self.scan_yaw, raw_frame=raw_frame)
                else:
                    self.race_command = self.race.step(
                        frame, self.last_scan, self.travel, stamp * 1e-9, lane,
                        self.steer, self.scan_yaw)
            except Exception as exc:
                self.stop('lane_lost' if str(exc) == 'lane missing after stripes' else 'mission_error')
                self.get_logger().error(str(exc))
                return
            v, w = self.race_command
            if not (isfinite(v) and isfinite(w) and abs(v) <= 0.30 and abs(w) <= 2.0):
                self.stop('invalid_command')
            elif not self.manage_runtime and self.race_command == (0.0, 0.0) and previous != self.race_command:
                self.publish()
            self.stop_on_fault()
        if self.race_mode and self.frame_valid:
            # На диск кадры идут от кнопки СТАРТ до 5 с после остановки. Кольцо последних
            # секунд («чёрный ящик») собирается всегда.
            if self.enabled:
                self.record_until_ns = stamp + 5_000_000_000
            self.recorder.push(raw_frame, stamp * 1e-9, self.race.stage if self.enabled else
                               (self.last_reason or 'disarmed'), error, self.race_command,
                               self.travel.speed, to_file=stamp <= self.record_until_ns)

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
            if getattr(self,'bibika',False):
                self.race.od = msg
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
        off_lane_manoeuvre = (
            self.race_mode and getattr(self, 'race', None) is not None
            and self.race.stage in (
                'SLALOM_INIT', 'SLALOM_BOXES', 'SLALOM_RECOVER', 'PARK_PIVOT_IN',
                'PARK_DRIVE_IN', 'PARK_REVERSE', 'PARK_PIVOT_OUT', 'Парковка',
                'construction_shift', 'construction_bypass',
                'parking_turn_in', 'parking_enter', 'parking_hold',
                'parking_reverse', 'parking_turn_out',
            )
        )
        planned_wait = (getattr(self, 'bibika', False) and getattr(self, 'enabled', False)
                        and self.race.stage in ('5 полос', 'gate_wait')
                        and self.race_command == (0., 0.))
        if self.paired_tapes and self.error is None and not off_lane_manoeuvre and not planned_wait:
            if (not getattr(self, 'enabled', True)
                    or getattr(self, 'lane_lost_count', 1) >= getattr(self, 'lane_lost_frames', 1)):
                return 'lane_lost'
        simulation_manoeuvre = (
            self.race_mode and self.get_parameter('use_sim_time').value
            and self.race.middle.road_localized
            and self.race.stage in ('construction_bypass', 'construction_shift',
                                    'construction_search')
        )
        # Only relax a front-sector hit for a stationary gate wait or a
        # retreat. Reverse commands still require the rear scan below.
        front_exempt = (planned_wait and self.race.stage == 'gate_wait') or (
            getattr(self, 'bibika', False) and self.enabled
            and self.race.stage in ('SLALOM_RECOVER', 'PARK_REVERSE')
            and self.race_command[0] < 0 and self.race_command[1] == 0
            and getattr(self, 'last_scan', None) is not None)
        if (getattr(self, 'bibika', False) and self.enabled
                and getattr(self, 'race', None) is not None and self.race.stage == 'SLALOM_BOXES'
                and getattr(self, 'last_scan', None) is not None and self.scan_reason is None):
            from .control import box_sweep_blocked
            from .bibika import scan_points_robot
            pts = scan_points_robot(self.last_scan, self.race.cfg["laser_x_offset"])
            if box_sweep_blocked(pts, *self.race_command):
                return 'obstacle'
        if simulation_manoeuvre:
            scan = self.last_scan
            clearance = Scan(scan.ranges, scan.angle_min + self.scan_yaw,
                             scan.angle_increment, self.race.middle.scan_x)
            if construction_obstacle(clearance.xy, *self.race_command):
                return 'obstacle'
        elif (self.scan_reason == 'obstacle' and not front_exempt and getattr(self, 'bibika', False)
              and getattr(self, 'enabled', False) and getattr(self, 'race', None) is not None
              and self.race.stage in ('SLALOM_BOXES', 'SLALOM_RECOVER', 'PARK_DRIVE_IN',
                                      'INNER_TO_GATE', 'TO_FINISH')
              and getattr(self, 'last_scan', None) is not None):
            reason = slalom_scan_fault(self.last_scan, self.scan_yaw,
                                       self.race.cfg["laser_x_offset"], *self.race_command)
            if reason:
                return reason
        elif self.scan_reason and not (front_exempt and self.scan_reason == 'obstacle'):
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

    def ap_command_cb(self, msg):
        self.ap_command = (msg.twist.linear.x, msg.twist.angular.z)
        self.ap_command_ns = self.get_clock().now().nanoseconds

    def watch_motion(self):
        """Раз в такт: есть ли движение при команде. Пишет событие в журнал, ничем не управляет."""
        now = self.get_clock().now().nanoseconds
        age = None if self.ap_command_ns is None else (now - self.ap_command_ns) * 1e-9
        gyro = getattr(getattr(self, 'race', None), 'diag', {}).get('w_odom', 0.0) if self.bibika else 0.0
        event = self.motion.update(now * 1e-9, self.race_command, self.ap_command, age,
                                   self.travel.speed, gyro or 0.0)
        if event:
            self.get_logger().info('MOTION ' + json.dumps(event, ensure_ascii=False))

    def ap_status_cb(self, msg):
        self.ap_status = msg
        self.ap_status_ns = self.get_clock().now().nanoseconds

    def _request_runtime_disable(self):
        if self.manage_runtime and self.runtime_enable_client and self.runtime_enable_client.service_is_ready():
            self.runtime_enable_client.call_async(SetBool.Request(data=False))

    def _advance_runtime_resume(self):
        '''Re-enter Guided and robocar_runtime enable after planned race pauses. Never auto-arms.'''
        now = self.get_clock().now().nanoseconds
        if (self.ap_status is None or self.ap_status_ns is None
                or now - self.ap_status_ns > 1_500_000_000):
            self.stop('ap_status_stale')
            return False
        if not self.ap_status.armed or not self.ap_status.flying or self.ap_status.failsafe:
            self.stop('autopilot_not_ready')
            return False
        if self.resume_future is not None:
            if monotonic() > self.service_deadline:
                self.stop('runtime_timeout')
                return False
            if not self.resume_future.done():
                return False
            try:
                result = self.resume_future.result()
            except Exception:
                self.stop('runtime_service_error')
                return False
            self.resume_future = None
            if self.resume_state == 'switching_mode':
                if not getattr(result, 'status', False):
                    self.stop('guided_switch_failed')
                    return False
                self.resume_state = 'await_guided'
            elif self.resume_state == 'enabling':
                if not getattr(result, 'success', False):
                    self.stop('runtime_enable_failed')
                    return False
                if self.ap_status.mode != 15:
                    self.stop('autopilot_not_ready')
                    return False
                self.resume_state = 'idle'
                self.drive_active = True
                return True
        if self.resume_state == 'await_guided':
            if monotonic() > self.service_deadline:
                self.stop('mode_timeout')
                return False
            if self.ap_status.mode != 15:
                return False
            self.resume_state = 'enabling'
        if self.resume_state == 'idle':
            if self.ap_status.mode != 15:
                if not self.mode_client or not self.mode_client.service_is_ready():
                    self.stop('mode_service_unavailable')
                    return False
                self.resume_state = 'switching_mode'
                self.service_deadline = monotonic() + 2
                self.resume_future = self.mode_client.call_async(self.mode_switch_type.Request(mode=15))
                return False
            self.resume_state = 'enabling'
        if self.resume_state == 'enabling':
            if not self.runtime_enable_client or not self.runtime_enable_client.service_is_ready():
                self.stop('runtime_service_unavailable')
                return False
            self.service_deadline = monotonic() + 2
            self.resume_future = self.runtime_enable_client.call_async(SetBool.Request(data=True))
            return False
        return False

    def front_nearest(self):
        """Ближайшее отражение в переднем секторе ±30°: (дальность, угол в градусах)."""
        scan = self.last_scan
        if scan is None:
            return None
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + self.scan_yaw + np.arange(len(ranges)) * scan.angle_increment
        ok = (np.cos(angles) >= cos(pi / 6)) & np.isfinite(ranges) & (ranges >= scan.range_min)
        if not ok.any():
            return None
        i = int(np.flatnonzero(ok)[np.argmin(ranges[ok])])
        angle = float(np.degrees(np.arctan2(np.sin(angles[i]), np.cos(angles[i]))))
        return round(float(ranges[i]), 3), round(angle, 1)

    def light_state(self):
        """Что стартовая секция уже увидела на светофоре. Зелёный принимается только после
        запрещающего сигнала в том же месте, поэтому оператору важно знать, замечен ли он."""
        start = self.race.start
        state = dict(stop_seen=bool(start.saw_stop_light), stop_now=start.stop_count > 0,
                    green_frames=int(start.green_count), side=getattr(start, 'signal_side', 'left'))
        if getattr(start, 'other_side_frames', 0) >= 4:
            state['other_side'] = 'right' if state['side'] == 'left' else 'left'
        return state

    def front_count(self, limit_m):
        """Сколько лучей в переднем секторе ±30° ближе limit_m."""
        scan = self.last_scan
        if scan is None:
            return None
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + self.scan_yaw + np.arange(len(ranges)) * scan.angle_increment
        return int(np.count_nonzero((np.cos(angles) >= cos(pi / 6)) & np.isfinite(ranges)
                                    & (ranges >= scan.range_min) & (ranges < limit_m)))

    def stop_context(self, reason):
        """Собрать первичную причину остановки. Вызывается один раз на остановку."""
        now = self.get_clock().now().nanoseconds
        age = lambda ns: None if ns is None else round((now - ns) * 1e-9, 3)
        mission = getattr(self, 'race', None)
        primary = getattr(mission, 'stop_info', None) if getattr(self, 'bibika', False) else None
        ap = self.ap_status
        detail = {
            'reason': reason,
            'text': describe(reason, primary),
            'stage_before': getattr(mission, 'stage', None) if self.race_mode else None,
            'primary': primary,
            'lane_error': self.error,
            'lane_lost_frames': self.lane_lost_count,
            'scan_reason': self.scan_reason,
            'front_nearest_m_deg': self.front_nearest(),
            'command': list(self.race_command),
            # Последняя команда на выходе runtime и её возраст: дошла ли команда до автопилота.
            'ap_command': None if self.ap_command is None else [round(self.ap_command[0], 3),
                                                                round(self.ap_command[1], 3)],
            'ap_command_age_s': age(self.ap_command_ns),
            'motion': self.motion.snapshot(),
            'front_points_closer_0_5m': self.front_count(0.5),
            'v_odom': round(self.travel.speed, 3),
            'drive_active': self.drive_active,
            'resume_state': self.resume_state,
            'age_s': {'camera': age(self.image_ns), 'scan': age(self.scan_ns), 'odom': age(self.odom_ns),
                      'ap_status': age(self.ap_status_ns)},
            'operator_age_s': None if self.operator_seen is None else round(monotonic() - self.operator_seen, 3),
            'ap': None if ap is None else {'mode': int(ap.mode), 'armed': bool(ap.armed),
                                           'flying': bool(ap.flying), 'failsafe': list(ap.failsafe)},
            'mission': dict(getattr(mission, 'diag', {}) or {}) if getattr(self, 'bibika', False) else None,
            'camera_record': self.recorder.status(),
        }
        return detail

    def stop(self, reason):
        notify_error = None
        if self.manage_runtime and self.enabled:
            try:
                self.fault_pub.publish(String(data=reason))
            except Exception as exc:
                notify_error = exc
        # Снимок состояния до сброса. Только чтение полей в памяти: остановку это не задерживает.
        context = None
        if getattr(self, 'race_mode', False) and self.enabled:
            try:
                context = self.stop_context(reason)
            except Exception:  # noqa: BLE001 - диагностика не должна мешать остановке
                context = None
        was_active = self.drive_active or self.resume_future is not None
        self.race_command = (0.0, 0.0)
        self.enabled = False
        self.drive_active = False
        self.resume_state = 'idle'
        self.resume_future = None
        self.publish()
        if was_active:
            self._request_runtime_disable()
        # Запись на диск и сообщение пульту идут уже после нулевой команды.
        if context is not None:
            self.report_stop(reason, context)
        if notify_error is not None:
            self.get_logger().warning(f'fault publish failed: {notify_error}')
        if self.last_reason != reason:
            if reason in ('camera_stale','scan_stale','odom_stale'):
                stamp = {'camera_stale': self.image_ns, 'scan_stale': self.scan_ns,
                         'odom_stale': self.odom_ns}[reason]
                age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
                self.get_logger().info(f'STOP {reason} (age {age:.3f} s)')
            else:
                self.get_logger().info(f'STOP {reason}')
            self.last_reason = reason

    def report_stop(self, reason, context):
        """Первичная причина остановки: в журнал, в тему для пульта и в «чёрный ящик»."""
        try:
            self.stop_detail = context
            if self.recorder.directory or self.blackbox_dir:
                import os
                context['blackbox'] = self.recorder.dump(
                    reason, context, self.recorder.directory or os.path.expanduser(self.blackbox_dir))
            text = json.dumps(context, ensure_ascii=False, default=str)
            self.detail_pub.publish(String(data=text))
            self.get_logger().info('STOP DETAIL ' + text)
        except Exception as exc:  # noqa: BLE001
            try:
                self.get_logger().warning(f'stop detail failed: {exc}')
            except Exception:  # noqa: BLE001
                pass

    def stop_on_fault(self):
        if self.enabled:
            reason = self.fault()
            if reason:
                self.stop(reason)

    def enable(self, req, res):
        if not req.data:
            # Follow-up stop requests must preserve the recorded reason for the run.
            self.stop('operator' if self.enabled or not self.last_reason else self.last_reason)
            res.success, res.message = True, 'stopped'
        else:
            reason = self.fault() or LaneControl.pitch_fault(self)
            if self.manage_runtime:
                reason = reason or self.operator_fault()
                if self.attempt_used:
                    reason = 'restart_stack_required'
            if reason:
                self.stop(reason)
            else:
                if getattr(self, 'start_pitch', None) is not None:
                    self.lock_pitch()
                self.enabled = True
                self.attempt_used = True
                self.lane_lost_count = 0
                self.drive_active = False
                self.resume_state = 'idle'
                self.resume_future = None
                self.last_reason = None
            res.success, res.message = self.enabled, reason or 'enabled'
        return res

    def tick(self):
        if self.manage_runtime and self.enabled:
            reason = self.operator_fault()
            if reason:
                self.stop(reason)
                return
        if self.race_mode:
            stage = self.race.stage if self.enabled else (self.last_reason or 'disarmed')
            self.stage_pub.publish(String(data=stage))
            if stage != self.reported_stage:
                self.get_logger().info(f'Race: {stage}')
                self.reported_stage = stage
            if self.enabled and self.bibika and getattr(self.race, 'stats', ''):
                self.get_logger().info(
                    f"{stage} {self.race.stats} v_request={self.race_command[0]:.3f} v_odom={self.travel.speed:.3f}",
                    throttle_duration_sec=.25)
            self.diag_tick += 1
            if self.enabled and self.manage_runtime:
                self.watch_motion()
            cal = getattr(self, 'start_pitch', None)
            if self.diag_tick % 4 == 0 and (self.enabled or ((cal is not None or getattr(self, "fixed_horizon", None) is not None) and not self.attempt_used)):
                diag = dict(getattr(self.race, 'diag', {}) or {}) if self.bibika else {}
                diag.update(stage=stage, lane_error=self.error, command=list(self.race_command),
                            drive_active=self.drive_active, resume=self.resume_state,
                            frames=self.recorder.written, dropped=self.recorder.dropped,
                            record_error=self.recorder.error, record_enabled=self.recorder.enabled,
                            motion=self.motion.snapshot())
                if cal is not None:
                    diag['start_pitch'] = cal.status(self.get_clock().now().nanoseconds*1e-9)
                elif getattr(self, 'fixed_horizon', None) is not None:
                    diag['start_pitch'] = dict(reason='fixed', row=self.fixed_horizon)
                if self.bibika and stage == 'wait_green':
                    diag['light'] = self.light_state()
                self.diag_pub.publish(String(data=json.dumps(diag, ensure_ascii=False, default=str)))
        reason = self.fault()
        if self.manage_runtime and not self.enabled:
            return
        if reason or not self.enabled:
            self.stop(reason or self.last_reason or 'waiting_for_enable')
            return
        command = self.race_command if self.race_mode else (self.steer(self.speed) if self.error is not None else (0.0, 0.0))
        if self.manage_runtime:
            if self.race_mode and self.race.stage in ('finished', 'time_limit', 'mission_stop', 'finish_unconfirmed'):
                self.stop(self.race.stage)
                return
            if command == (0.0, 0.0):
                if self.resume_future is not None:
                    self.stop('resume_interrupted')
                    return
                if self.drive_active:
                    self.drive_active = False
                    self.resume_state = 'idle'
                    self.resume_future = None
                    self.publish(0.0, 0.0)
                return
            if not self.drive_active and not self._advance_runtime_resume():
                return
        if self.manage_runtime:
            v, w = command
            scale = max(1., abs(v) / self.max_linear_mps, abs(w) / self.max_angular_rps)
            command = (v / scale, w / scale)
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
        node.recorder.close()
        node.destroy_node()
        rclpy.try_shutdown()
