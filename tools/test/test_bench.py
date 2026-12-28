from types import SimpleNamespace
from time import monotonic

import pytest

from pixhawk_check import Check, OUTPUTS
from robocar_probe import SensorProbe


def replay(mode=4, armed=False, present=OUTPUTS, enabled=0, gap=1):
    check = Check()
    for i, t in enumerate((0, 1, 1 + gap, 2 + gap)):
        check.update(dict(mavpackettype='HEARTBEAT', type=10, autopilot=3,
                          base_mode=129 if armed and i == 1 else 1, custom_mode=mode), t)
        check.update(dict(mavpackettype='SYS_STATUS', onboard_control_sensors_present=present,
                          onboard_control_sensors_enabled=enabled), t)
    return check.finish()


def test_hold_with_blocked_outputs():
    assert replay() == 0


@pytest.mark.parametrize('change', [dict(armed=True), dict(mode=15), dict(present=0),
                                    dict(enabled=OUTPUTS), dict(gap=5)])
def test_bad_bench_state(change):
    assert replay(**change) == 1


@pytest.mark.parametrize('stream, code', [({}, 0), ({'max_gap_s': 0.41}, 1),
                                           ({'count': 0}, 1), ({'stale_count': 1}, 1),
                                           ({'invalid_count': 1}, 1)])
def test_camera_and_lidar(stream, code):
    now = monotonic()
    healthy = dict(first=now - 1, last=now, count=15)
    probe = SimpleNamespace(results={'camera': healthy, 'scan': {**healthy, **stream}})
    assert SensorProbe.report(probe, ('camera', 'scan')) == code


def test_probe_loads_installed_config():
    import rclpy
    rclpy.init()
    try:
        probe = SensorProbe()
        try:
            assert probe.width > 0
            assert probe.report(('camera', 'scan')) == 1
        finally:
            probe.destroy_node()
    finally:
        rclpy.try_shutdown()


def test_front_obstacle_is_distinct_from_corrupt_scan():
    from math import pi
    from sensor_msgs.msg import LaserScan

    result = {}
    bench = SimpleNamespace(observe=lambda *_: result)
    scan = LaserScan(angle_min=-pi, angle_increment=pi/180, range_min=0.05,
                     range_max=8.0, ranges=[2.0] * 360)
    scan.ranges[350] = 0.21
    scan.ranges[180] = 0.1
    SensorProbe.scan(bench, scan)
    assert result['obstacle_count'] == 1
    assert result['nearest_m'] == pytest.approx(0.21)
    assert result['angle_deg'] == -10
    assert 'invalid_count' not in result
