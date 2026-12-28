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


@pytest.mark.parametrize('race_mode, reliable', [(False, True), (True, True), (False, False)])
def test_motion_watchdog_and_rearm(race_mode, reliable):
    # Isolate test publishers, even in a terminal connected to the robocar.
    prefix = f'/test_{uuid4().hex}'
    args = ['--ros-args']
    if not reliable:
        args.extend(['-p', 'lane_control:camera_reliable:=false'])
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
    images = bench.create_publisher(Image, '/camera/image_raw', 1 if reliable else qos_profile_sensor_data)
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
        # On robot 10 the zero-angle ray points backwards. The front is at ±pi.
        scan.ranges[180] = 0.2
        until(lambda: controller.last_scan.ranges[180] < 0.21, send)
        assert controller.enabled and moving()
        scan.ranges[180] = 2.0
        scan.ranges[0] = 0.2
        until(lambda: controller.last_reason == 'obstacle' and stopped(), send)
        assert not controller.enabled

        scan.ranges[0] = 2.0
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


@pytest.mark.parametrize('race_mode', [False, True])
def test_paired_tapes_require_a_current_pair(race_mode):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100))
    node = SimpleNamespace(get_clock=lambda: clock, image_ns=90, scan_ns=90, odom_ns=90,
                           race_mode=race_mode, scan_reason=None, paired_tapes=True,
                           error=None, get_parameter=lambda _: SimpleNamespace(value=False))
    assert LaneControl.fault(node) == 'lane_lost'


def test_manage_runtime_refuses_resume_when_disarmed_or_safety_off():
    from types import SimpleNamespace

    stopped = []
    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_000_000))
    node = SimpleNamespace(
        get_clock=lambda: clock,
        ap_status=SimpleNamespace(armed=False, flying=False, mode=4, failsafe=[]),
        ap_status_ns=900_000_000,
        resume_future=None,
        resume_state='idle',
        drive_active=False,
        stop=stopped.append,
    )
    assert LaneControl._advance_runtime_resume(node) is False
    assert stopped == ['autopilot_not_ready']


def test_operator_lost_and_safety_blocked():
    from types import SimpleNamespace
    node = SimpleNamespace(operator_seen=monotonic()-1)
    assert LaneControl.operator_fault(node) == 'operator_timeout'
    node.operator_seen = monotonic()
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100))
    node.ap_status_ns = 99
    node.ap_status = SimpleNamespace(armed=True, flying=False, mode=15, failsafe=[])
    assert LaneControl.operator_fault(node) == 'autopilot_not_ready'


@pytest.mark.parametrize('stage, expected', [
    ('lane_to_construction', 'lane_lost'),
    ('parking_enter', None),
    ('parking_hold', None),
    ('parking_align', 'lane_lost'),
    ('parking_turn_in', None),
    ('parking_reverse', None),
    ('parking_turn_out', None),
    ('parking_exit', 'lane_lost'),
    ('parking_search', 'lane_lost'),
    ('construction_shift', None),
    ('construction_bypass', None),
])
def test_paired_tapes_allows_off_lane_manoeuvres(stage, expected):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100))
    race = SimpleNamespace(stage=stage, middle=SimpleNamespace(road_localized=False))
    node = SimpleNamespace(
        get_clock=lambda: clock, image_ns=90, scan_ns=90, odom_ns=90,
        race_mode=True, race=race, scan_reason=None, paired_tapes=True,
        error=None, frame_valid=True, race_command=(0.0, 0.0),
        get_parameter=lambda _: SimpleNamespace(value=False),
    )
    assert LaneControl.fault(node) == expected



def test_reverse_without_tapes_still_checks_rear_and_camera():
    from types import SimpleNamespace as NS

    scan = NS(ranges=[2.] * 360, angle_min=-pi, angle_increment=pi/180,
              range_min=.05, range_max=8.)
    node = NS(get_clock=lambda: NS(now=lambda: NS(nanoseconds=100)),
              get_parameter=lambda _: NS(value=False), image_ns=90, scan_ns=90, odom_ns=90,
              race_mode=True, race=NS(stage='parking_reverse', middle=NS(road_localized=True)),
              race_command=(-.05, 0.), paired_tapes=True, error=None, frame_valid=True,
              scan_reason=None, last_scan=scan, scan_yaw=0.)
    assert LaneControl.fault(node) is None
    scan.ranges[0] = .20
    assert LaneControl.fault(node) == 'rear_obstacle'
    node.frame_valid = False
    assert LaneControl.fault(node) == 'camera_obscured'
    node.odom_ns = None
    assert LaneControl.fault(node) == 'odom_missing'


def test_real_construction_keeps_front_stop():
    from types import SimpleNamespace as NS
    node = NS(get_clock=lambda: NS(now=lambda: NS(nanoseconds=100)),
              get_parameter=lambda _: NS(value=False), image_ns=90, scan_ns=90, odom_ns=90,
              race_mode=True, race=NS(stage='construction_bypass', middle=NS(road_localized=True)),
              race_command=(.05, 0.), paired_tapes=True, error=None, frame_valid=True,
              scan_reason='obstacle')
    assert LaneControl.fault(node) == 'obstacle'

def test_paired_tapes_lane_lost_debounce():
    from types import SimpleNamespace as NS

    node = NS(get_clock=lambda: NS(now=lambda: NS(nanoseconds=100)),
              get_parameter=lambda _: NS(value=False), image_ns=90, scan_ns=90, odom_ns=90,
              race_mode=True, race=NS(stage='sprint', middle=NS(road_localized=False)),
              race_command=(.10, 0.), paired_tapes=True, error=None, frame_valid=True,
              scan_reason=None, enabled=True, lane_lost_frames=4, lane_lost_count=3)
    assert LaneControl.fault(node) is None
    node.lane_lost_count = 4
    assert LaneControl.fault(node) == 'lane_lost'
    node.enabled = False
    node.lane_lost_count = 1
    assert LaneControl.fault(node) == 'lane_lost'

@pytest.mark.parametrize('stage,cmd,scan,expected',[
    ('5 полос',(0.,0.),None,None),
    ('5 полос',(.1,0.),None,'lane_lost'),
    ('5 полос',(0.,0.),'obstacle','obstacle'),
    ('gate_wait',(0.,0.),None,None),
    ('gate_wait',(.08,0.),'obstacle','obstacle'),
    ('TO_FINISH',(.10,0.),None,'lane_lost'),
    ('SLALOM_RECOVER',(.078,.35),'obstacle','obstacle'),
    ('gate_wait',(0.,0.),'obstacle',None),
    ('gate_wait',(0.,0.),'scan_invalid','scan_invalid'),
    ('SLALOM_RECOVER',(-.11,0.),'obstacle',None),
    ('PARK_DRIVE_IN',(.08,0.),'obstacle','obstacle'),
    ('TO_FINISH',(.10,0.),'obstacle','obstacle'),
    ('BUMPS_ZIGZAG',(0.,0.),None,'lane_lost'),
    ('BUMPS_ZIGZAG',(.10,0.),'obstacle','obstacle')])
def test_stationary_stripe_pause(stage,cmd,scan,expected):
    from types import SimpleNamespace as NS
    lidar = NS(ranges=[2.] * 360, angle_min=-pi, angle_increment=pi/180,
               range_min=.05, range_max=8.)
    if scan == 'obstacle':
        lidar.ranges[0] = .30
    n=NS(last_scan=lidar,scan_yaw=pi,get_clock=lambda:NS(now=lambda:NS(nanoseconds=100)),image_ns=90,scan_ns=90,odom_ns=90,
         race_mode=True,race=NS(stage=stage,cfg={"laser_x_offset":-.13}),scan_reason=scan,paired_tapes=True,enabled=True,
         bibika=True,error=0. if scan == "obstacle" and cmd[0] else None,frame_valid=True,race_command=cmd,get_parameter=lambda _:NS(value=False))
    assert LaneControl.fault(n)==expected


@pytest.mark.parametrize('stage', ['SLALOM_BOXES','SLALOM_RECOVER','PARK_DRIVE_IN','INNER_TO_GATE','TO_FINISH'])
def test_slalom_boxes_uses_swept_corridor_fault(stage):
    from types import SimpleNamespace as NS
    scan = NS(ranges=[2.] * 360, angle_min=-pi, angle_increment=pi / 180,
              range_min=.05, range_max=8.)
    # Side box at ~29 deg (34 cm range) is outside the swept corridor -> allowed
    scan.ranges[29] = .34
    n = NS(get_clock=lambda: NS(now=lambda: NS(nanoseconds=100)), image_ns=90, scan_ns=90, odom_ns=90,
           race_mode=True, race=NS(stage=stage, cfg={'laser_x_offset': -0.13}),
           scan_reason='obstacle', last_scan=scan, scan_yaw=pi, paired_tapes=True, enabled=True,
           bibika=True, error=0.0, frame_valid=True, race_command=(.08, 0.),
           get_parameter=lambda _: NS(value=False))
    assert LaneControl.fault(n) is None
    # Box directly ahead (index 0 when scan_yaw=pi) inside swept corridor -> obstacle stop
    scan.ranges[0] = .30
    assert LaneControl.fault(n) == 'obstacle'


    if stage == 'SLALOM_RECOVER':
        n.race_command = (-.11, 0.)
        scan.ranges[180] = .25
        assert LaneControl.fault(n) == 'rear_obstacle'


@pytest.mark.parametrize("reason", ["time_limit", "finished", "mission_stop", "finish_unconfirmed"])
def test_acknowledging_stop_does_not_erase_mission_result(reason):
    from types import SimpleNamespace
    reasons = []
    node = SimpleNamespace(last_reason=reason, enabled=False, stop=reasons.append)
    res = LaneControl.enable(node, SimpleNamespace(data=False), SimpleNamespace())
    assert res.success and reasons == [reason]
    node.enabled = True
    LaneControl.enable(node, SimpleNamespace(data=False), SimpleNamespace())
    assert reasons[-1] == 'operator'
