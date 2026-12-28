from math import cos, inf, nan, pi, sin, tan

import cv2

import numpy as np
import pytest

from autorace_67.control import GroundLane, construction_obstacle, lane_error, scan_fault, velocity


def image(offset=0, left=True, right=True):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    if left:
        frame[:, 132 + offset:140 + offset] = (0, 255, 255)
    if right:
        frame[:, 500 + offset:508 + offset] = 255
    return frame


HSV_YELLOW = ((15, 85, 95), (40, 255, 255))
HSV_WHITE = ((0, 0, 165), (179, 62, 255))


@pytest.mark.parametrize('left,right', [(True, True), (True, False), (False, True)])
def test_lane_direction(left, right):
    for offset in (-60, 0, 60):
        error = lane_error(image(offset, left, right), HSV_YELLOW, HSV_WHITE, 0.58)
        assert error == pytest.approx(-offset / 320, abs=0.01)


def test_lost_lane():
    assert lane_error(image(left=False, right=False), HSV_YELLOW, HSV_WHITE, 0.58) is None


def test_scan_geometry_and_invalid_data():
    def reason(values):
        return scan_fault(values, 0, pi / 180, 0.05, 8)
    ranges = [inf] * 360
    ranges[180] = 0.2
    assert reason(ranges) is None
    ranges[-10] = 0.34
    assert reason(ranges) == 'obstacle'
    assert reason([nan] * 360) == 'scan_invalid'
    assert reason([]) == 'scan_invalid'
    assert reason([0] * 360) == 'scan_invalid'


def test_turn_limited_and_slows_down():
    assert velocity(0, 0, 1.4, 0.05, 0.14, 1) == (0.14, 0.0)
    assert velocity(-0.9, -10, 1.4, 0.05, 0.14, 1) == (0.07, -1.0)


def test_bend_visible_above_a_transverse_marking():
    frame = image()
    frame[:330] = image(-90)[:330]
    frame[330:395] = 255
    assert lane_error(frame, HSV_YELLOW, HSV_WHITE, 0.58) > 0.08



@pytest.mark.parametrize('offset', [-0.12, 0.0, 0.12])
def test_projected_lane_distinguishes_track_centre(offset):
    detector = GroundLane(0.20, 0.065, camera_y=0.0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    f = 320 / tan(detector.hfov / 2)
    for lateral, colour in [(offset + 0.325, (0, 255, 255)),
                            (offset - 0.325, (255, 255, 255))]:
        points = []
        for distance, edge in [(0.16, -0.015), (1.15, -0.015),
                               (1.15, 0.015), (0.16, 0.015)]:
            ahead = distance - 0.065
            depth = ahead * cos(0.20) + 0.103 * sin(0.20)
            height = 0.103 * cos(0.20) - ahead * sin(0.20)
            points.append((round(320 - f * (lateral + edge) / depth),
                           round(240 + f * height / depth)))
        cv2.fillConvexPoly(frame, np.asarray(points, dtype=np.int32), colour)
    heading = detector.error(frame, HSV_YELLOW, HSV_WHITE)
    assert heading == pytest.approx(2.5 * offset, abs=0.08)

def test_construction_guard_checks_swept_body_and_wheels():
    assert not construction_obstacle(np.array([[0.18, 0.21]]), 0.09, 0.0)
    assert construction_obstacle(np.array([[0.11, 0.02]]), 0.13, 0.0)
    assert construction_obstacle(np.array([[-0.18, 0.11]]), 0.0, -0.8)
    assert construction_obstacle(np.array([[0.0, 0.115]]), 0.0, 0.0)


@pytest.mark.parametrize('offset', [-36, 0, 36])
def test_robocar10_paired_tapes(offset):
    from pathlib import Path

    import yaml

    from autorace_67.control import paired_tape_error

    path = Path(__file__).parents[1] / 'config' / 'robocar10.yaml'
    cfg = yaml.safe_load(path.read_text())['lane_control']['ros__parameters']
    colours = [(tuple(cfg[k + '_low']), tuple(cfg[k + '_high'])) for k in ('yellow', 'white')]
    frame = np.full((480, 640, 3), 65, dtype=np.uint8)
    for x in range(0, 640, 160):
        frame[395:440, x:x + 80] = 220
    assert paired_tape_error(frame, *colours) is None
    for side, colour in [(-1, (140, 171, 210)), (1, (201, 210, 218))]:
        for y in range(270, 325):
            centre = round(320 + offset + side * (153 + 3.75 * (y - 290)))
            frame[y, max(0, centre - 8):centre + 8] = colour
        if side == -1:
            assert paired_tape_error(frame, *colours) is None
    assert paired_tape_error(frame, *colours) == pytest.approx(-offset / 320, abs=.005)
    frame[275:325, 320:] = 190
    assert paired_tape_error(frame, *colours) is None
    assert paired_tape_error(frame, *colours, single_tape_fallback=True) is None


@pytest.mark.parametrize('side', [-1, 1])
def test_robocar10_paired_tapes_single_fallback_on_turns(side):
    from pathlib import Path

    import yaml

    from autorace_67.control import paired_tape_error

    path = Path(__file__).parents[1] / 'config' / 'robocar10.yaml'
    cfg = yaml.safe_load(path.read_text())['lane_control']['ros__parameters']
    colours = [(tuple(cfg[k + '_low']), tuple(cfg[k + '_high'])) for k in ('yellow', 'white')]
    frame = np.full((480, 640, 3), 65, dtype=np.uint8)
    colour = (140, 171, 210) if side == -1 else (201, 210, 218)
    offset = 24 * side
    for y in range(270, 325):
        centre = round(320 + offset + side * (153 + 3.75 * (y - 290)))
        frame[y, max(0, centre - 8):centre + 8] = colour
    assert paired_tape_error(frame, *colours) is None
    assert paired_tape_error(frame, *colours, single_tape_fallback=True) == pytest.approx(
        -offset / 320, abs=0.01)


@pytest.mark.parametrize('horizon', [202., 249.2])
def test_tape_geometry_two_camera_heights(horizon):
    from autorace_67.control import paired_tape_error
    frame = np.full((480, 640, 3), 60, np.uint8)
    for row in range(int(horizon)+26, int(horizon)+74):
        offset = int(3.75*(row-horizon))
        for x, colour in [(320-offset, (0,190,245)), (320+offset, (230,230,230))]:
            frame[row, x-7:x+7] = colour
    assert abs(paired_tape_error(frame, HSV_YELLOW, HSV_WHITE, horizon=horizon)) < .01
    assert paired_tape_error(frame, HSV_YELLOW, HSV_WHITE, horizon=0.) is None


def test_second_lane_across_white_border_needs_dark_inside():
    from autorace_67.control import paired_tape_error
    frame = np.full((480, 640, 3), 65, np.uint8)
    for row in range(231, 274):
        x = int(382+3.5*(row-231))
        frame[row, x:x+14] = 225
        frame[row, x+42:x+64] = 222
    assert paired_tape_error(frame, HSV_YELLOW, HSV_WHITE, True, horizon=202.) is not None
    frame[:, :] = 210
    assert paired_tape_error(frame, HSV_YELLOW, HSV_WHITE, True, horizon=202.) is None

def test_robocar10_yellow_brake_stripes_keep_right_white_fallback():
    from pathlib import Path

    import yaml

    from autorace_67.control import paired_tape_error

    path = Path(__file__).parents[1] / 'config' / 'robocar10.yaml'
    cfg = yaml.safe_load(path.read_text())['lane_control']['ros__parameters']
    colours = [(tuple(cfg[k + '_low']), tuple(cfg[k + '_high'])) for k in ('yellow', 'white')]
    frame = np.full((480, 640, 3), 65, dtype=np.uint8)
    # Wide transverse yellow brake stripes pushing yellow occupancy above 0.25.
    frame[284:302, 80:460] = (140, 171, 210)
    frame[308:320, 80:460] = (140, 171, 210)
    # Clean right white tape remains intact.
    for y in range(270, 325):
        centre = round(320 + (153 + 3.75 * (y - 290)))
        frame[y, max(0, centre - 8):centre + 8] = (201, 210, 218)
    assert paired_tape_error(frame, *colours, single_tape_fallback=True) == pytest.approx(0.0, abs=0.02)


def test_slow_slalom_side_clearance():
    from types import SimpleNamespace
    from autorace_67.control import slalom_scan_fault
    s = SimpleNamespace(angle_min=-np.pi, angle_increment=np.pi/180,
                        range_min=.05, range_max=8., ranges=[2.]*360)
    def check(v=.08, w=0.):
        return slalom_scan_fault(s,np.pi,-.13,v,w)
    for sign in (-1,1):
        s.ranges=[2.]*360
        s.ranges[sign*29]=.33
        assert check() is None
        assert check(.1)=='obstacle'
        assert check(0.)=='obstacle'
        assert check(-.05)=='obstacle'
        assert check(.08,sign*.36)=='obstacle'
        s.ranges[0]=.349
        assert check()=='obstacle'
        s.ranges[0]=float('nan')
        assert check()=='scan_invalid'
        s.ranges[0]=2.
        s.ranges[sign*29]=.26
        assert check()=='obstacle'
