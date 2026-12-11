from math import inf, nan, pi

import numpy as np
import pytest

from autorace_67.control import lane_error, scan_fault, velocity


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
