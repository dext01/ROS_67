from types import SimpleNamespace
from unittest.mock import Mock

from nav_msgs.msg import Odometry
import pytest

from autorace_67.race import Race, Travel


def pose(x, seconds, frame='odom'):
    msg = Odometry(child_frame_id='base_link')
    msg.header.frame_id = frame
    msg.header.stamp.sec = seconds
    msg.pose.pose.position.x = x
    msg.pose.pose.orientation.w = 1.0
    return msg


def test_bad_odometry_cannot_advance_a_station():
    travel = Travel()
    assert travel.update(pose(9.0, 10))
    assert travel.update(pose(9.2, 11))
    assert not travel.update(pose(9.21, 10))
    assert not travel.update(pose(9.21, 12, 'map'))
    assert not travel.update(pose(30.0, 12))
    assert not travel.update(pose(float('nan'), 12))
    assert travel.distance == pytest.approx(0.2)
    assert travel.update(pose(9.05, 12))
    assert travel.distance == pytest.approx(0.35)


def test_sections_handoff_and_terminal_stop():
    start, middle, end = Mock(), Mock(), Mock()
    start.step.side_effect = [('sprint', 0.26, False), ('brake_complete', 0.0, True)]
    middle.step.return_value = ('parking_exited', 0.0, 0.0, True)
    end.step.return_value = ('FINISHED', 0.0, 0.0, True)
    race = Race(start, middle, end)
    travel = Travel()
    assert travel.update(pose(0.0, 1))
    scan = SimpleNamespace(ranges=[], angle_min=0.0, angle_increment=0.1)
    args = (None, scan, travel)
    lane = (0.14, 0.0)
    steer = lambda speed: (speed, 0.0)
    assert race.step(*args, 1, lane, steer) == (0.26, 0.0)
    for t, section in [(2, 'middle'), (3, 'end'), (4, 'finished'), (5, 'finished')]:
        assert race.step(*args, t, lane, steer) == (0, 0)
        assert race.section == section
    middle.step.assert_called_once()
    end.step.assert_called_once()


def test_attempt_timeout_blocks_new_commands():
    race = Race(Mock(), Mock(), Mock())
    race.green_time = 30.0
    assert race.step(None, None, Travel(), 270.0, (0.14, 0.0), None) == (0.0, 0.0)
    assert race.stage == 'time_limit'
    race.start.step.assert_not_called()



def test_construction_detector_waits_until_after_lane_section():
    middle = Mock()
    middle.step.return_value = ('construction_search', 0.0, 0.0, False)
    race = Race(Mock(), middle, Mock(), construction_after_m=6.5)
    race.section = 'middle'
    race.origin = 0.0
    travel = Travel()
    travel.distance = 3.0
    scan = SimpleNamespace(ranges=[], angle_min=0.0, angle_increment=0.1)
    lane = (0.14, 0.1)
    assert race.step(None, scan, travel, 10.0, lane, None) == lane
    assert race.stage == 'lane_to_construction'
    middle.step.assert_not_called()
    travel.distance = 6.6
    race.step(None, scan, travel, 40.0, lane, None)
    middle.step.assert_called_once()

def test_passes_unconfirmed_parking_to_approach_gate():
    middle = Mock(construction_slots=(0.0, 0.49, 0.98))
    middle.step.return_value = ('parking_search', 0.14, 0.0, False)
    end = Mock()
    end.step.return_value = ('GATE_APPROACH', 0.12, 0.0, False)
    race = Race(Mock(), middle, end)
    race.section = 'middle'
    travel = Travel()
    assert travel.update(pose(0.0, 1))
    scan = SimpleNamespace(ranges=[], angle_min=0.0, angle_increment=0.1)
    lane = (0.14, 0.0)
    race.step(None, scan, travel, 100.0, lane, None)
    travel.distance = 4.01
    race.step(None, scan, travel, 131.0, lane, None)
    assert race.stage == 'parking_skipped'
    assert race.step(None, scan, travel, 132.0, lane, None) == (0.12, 0.0)
    end.step.assert_called_once()


def test_bump_limit_preserves_curvature_and_stops_on_lane_loss():
    race = Race(Mock(), Mock(), Mock(), construction_after_m=7.8)
    race.section = 'middle'
    race.origin = 0.0
    travel = Travel()
    lane = (0.14, -0.07)
    for distance in (4.20, 4.49, 5.18, 5.55):
        travel.distance = distance
        command = race.step(None, None, travel, 30.0, lane, None)
        assert command == pytest.approx((0.10, -0.05))
        assert race.step(None, None, travel, 30.1, None, None) == (0.0, 0.0)
        slow = (0.08, 0.03)
        assert race.step(None, None, travel, 30.2, slow, None) == slow
    travel.distance = 5.56
    assert race.step(None, None, travel, 40.0, lane, None) == lane


@pytest.mark.parametrize('elapsed, distance', [(25., 0.), (8., 4.)])
def test_unresolved_parking_search_is_bounded_even_without_slots(elapsed, distance):
    middle = Mock(construction_slots=())
    middle.step.return_value = ('parking_search', .1, 0., False)
    race = Race(Mock(), middle, Mock())
    race.section = 'middle'
    travel = Travel()
    scan = SimpleNamespace(ranges=[], angle_min=0., angle_increment=.1)
    race.step(None, scan, travel, 0., (.1, 0.), None)
    travel.distance = distance
    assert race.step(None, scan, travel, elapsed, (.1, 0.), None) == (0., 0.)
    assert (race.stage, race.section) == ('parking_skipped', 'end')
