"""Регрессии №10. Проверки входов датчиков, решений и условий остановки."""
from pathlib import Path
from types import SimpleNamespace as NS
import math

import cv2
import numpy as np
import pytest
import yaml

from autorace_67 import bibika
from autorace_67.node import LaneControl
from autorace_67.reasons import describe
from autorace_67.start import StartSection
from autorace_67.vision_track import finish_on_bend
from test_bibika import fixture, start_from
from test_restart import (after_stripes, drive_mission, drive_slalom, flag, light_frame,
                          mission_at_construction, wait_at_gate)


@pytest.mark.parametrize('lost', [1, 3, 4, 7, 8, 35, 80])
@pytest.mark.parametrize('red', [30, 800])
def test_local_gate_dropout_is_not_a_lift(monkeypatch, lost, red):
    def points(t):
        return [] if 20 <= round(t*10) < 20+lost else flag()
    m, _, command = wait_at_gate(monkeypatch, lambda t: red, points, steps=110)
    assert m.stage == 'gate_wait' and command == (0., 0.)
    assert m.diag['gate_lidar_alive'] and not m.diag['gate_lift_confirmed']


def test_gate_unrelated_object_next_to_post_is_not_lift(monkeypatch):
    def points(t):
        return flag() if t < 3 else [(.66, -.24), (.66, -.235)]
    m, _, cmd = wait_at_gate(monkeypatch, lambda t: 400, points, steps=85)
    assert m.stage == 'gate_wait' and cmd == (0., 0.)


def test_gate_counts_distinct_stamps_only(monkeypatch):
    m, scan, step = start_from(monkeypatch, 'gate')
    stamp = NS(sec=100, nanosec=0)
    scan.header = NS(stamp=stamp)
    monkeypatch.setattr(bibika, 'detect_white_stopline', lambda *a: (True, 1., 6))
    monkeypatch.setattr(bibika, 'detect_gate_bar', lambda *a: (500, 10))
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **k: (0., [], [], []))
    monkeypatch.setattr(bibika, 'scan_points_robot',
                        lambda *a: np.array(flag()+[(1.5, 0.), (1.5, .05)]))
    x = 0.
    for i in range(7, 135):
        m.mode = 4 if m.stage == 'gate_wait' else 15
        if m.mode != 4:
            x += .03
        step(i, x)
    assert m.stage == 'gate_wait' and m.diag['gate_flag_scans'] == 1


@pytest.mark.parametrize('error', [None, .06, -.40])
def test_retries_end_in_zero_without_progress(monkeypatch, error):
    m, _, step = after_stripes(monkeypatch, error)
    for i in range(7, 90):
        cmd = step(i, .002*(-1)**i)
        if m.stage == 'mission_stop':
            break
    assert cmd == (0., 0.) and m.stage == 'mission_stop'
    assert m.stop_info['code'] == 'launch_stalled'
    assert m.stop_info['attempts'] == 2 and 6 <= m.stop_info['waited_s'] < 6.25
    assert step(i+1, .06) == (0., 0.)


def test_rocking_with_no_lane_can_trip_distance_guard_first(monkeypatch):
    m, _, step = after_stripes(monkeypatch)
    for i in range(7, 90):
        cmd = step(i, .004*(-1)**i)
        if m.stage == 'mission_stop':
            break
    assert m.stop_info['code'] == 'vision_timeout' and cmd == (0., 0.)
    assert m.stop_info['blind_s'] < 6


def test_launch_progress_is_net_forward_only():
    guard = bibika.LaunchAssist({})
    assert not guard.overdue(0., 0., 0., 0.)
    guard.attempts = 2
    for i in range(1, 60):
        assert not guard.overdue(i/10, .005*(-1)**i, .10, 0.)
    assert guard.attempts == 2 and guard.overdue(6., -.03, .10, 0.)
    assert not guard.overdue(6.1, .026, 0., 0.)
    assert guard.attempts == 0


def test_absolute_vision_timeout_independent_of_stall(monkeypatch):
    m, _, step = after_stripes(monkeypatch)
    # Медленный, но реальный ход. Путь меньше 40 см, скорость меньше 2 см/с.
    for i in range(7, 145):
        step(i, .001*(i-7))
        if m.stage == 'mission_stop':
            break
    assert m.stop_info['code'] == 'vision_timeout' and 12 <= m.stop_info['blind_s'] <= 12.3


def checker(distance, yaw, single=False):
    frame = np.full((480, 640, 3), 85, np.uint8)
    pitch = math.atan(45/215)
    def project(x, y):
        horizontal = (distance+x)*math.cos(yaw) + y*math.sin(yaw) - .065
        left = -(distance+x)*math.sin(yaw) + y*math.cos(yaw) + .00567
        z = horizontal*math.cos(pitch) + .103*math.sin(pitch)
        if z <= .02:
            return None
        down = .103*math.cos(pitch) - horizontal*math.sin(pitch)
        return (320-215*left/z, 240+215*down/z)
    for i in range(-5, 5):
        if single and i % 2:
            continue
        x, y = -.036*(i % 2), .053*i
        quad = [project(x, y), project(x+.036, y), project(x+.036, y+.053), project(x, y+.053)]
        if None in quad:
            continue
        cv2.fillConvexPoly(frame, np.rint(np.array(quad)*16).astype(np.int32),
                           (212, 220, 224), lineType=cv2.LINE_AA, shift=4)
    return cv2.GaussianBlur(frame, (5, 5), 1.2)


@pytest.mark.parametrize('yaw', [-.62, -.51, -.44, -.2, .1])
@pytest.mark.parametrize('distance', [.23, .30, .37])
def test_finish_checker_on_bend(yaw, distance):
    m, _, _ = fixture()
    assert finish_on_bend(checker(distance, yaw), m.cfg, yaw) == pytest.approx(distance, abs=.012)
    assert finish_on_bend(checker(distance, yaw, True), m.cfg, yaw) is None


def test_stop_bar_does_not_count_as_checker():
    m, _, _ = fixture()
    plain = np.full((480, 640, 3), 83, np.uint8)
    cv2.line(plain, (0, 440), (630, 240), (255, 255, 255), 33)
    for yaw in (-.75, -.45, 0.):
        assert finish_on_bend(plain, m.cfg, yaw) is None


@pytest.mark.parametrize('side', [1, -1])
def test_tracking_tight_step(side):
    trips, gap, _ = drive_slalom(side, (.80, 1.20, 1.60))
    assert trips == 0 and gap > 0, (trips, gap)


@pytest.mark.parametrize('side', [-1, 1])
def test_reject_too_tight_before_contact(monkeypatch, side):
    m = mission_at_construction(monkeypatch)
    stages, gap, stops, u = drive_mission(m, side, (.80, 1.17, 1.54), steps=180)
    assert stages[-1] == 'mission_stop' and gap > .015 and stops == 0
    assert m.stop_info['code'] == 'slalom_too_tight' and m.stop_info['spacing_m'] < .385
    assert u < .80


def test_slalom_blocked_preserves_check(monkeypatch):
    m, _, step = start_from(monkeypatch, 'slalom')
    m.sequence = iter([('SLALOM_BOXES', .082, .2)])
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *a: np.array([[.015, .014]]))
    with pytest.raises(RuntimeError, match='slalom footprint blocked'):
        step(9)
    assert m.stop_info['stage'] == 'SLALOM_BOXES'
    assert 'контур робота' in describe('mission_error', m.stop_info)


def test_default_left_profile_ignores_right_green_and_warns():
    cfg = yaml.safe_load((Path(__file__).parents[1]/'config/robocar10.yaml').read_text())
    section = StartSection(light_roi=(.115, .31, .21, .51), stop_frames=3)
    section.signal_side = cfg['lane_control']['ros__parameters']['light_side']
    section.track_signal = True
    assert section.signal_side == 'left'
    node = NS(race=NS(start=section))
    t = 0.
    for side, colour in [('right','red'), ('right','green'), ('left','red'),
                         ('left','yellow'), ('right','green'), ('left','green')]:
        for _ in range(6):
            t += .07
            stage = section.step(light_frame(side, colour), 0., 0., t)[0]
            if (side, colour) != ('left','green'):
                assert stage == 'wait_green'
        if (side, colour) == ('right','red'):
            assert LaneControl.light_state(node)['other_side'] == 'right'
    assert stage == 'sprint'

