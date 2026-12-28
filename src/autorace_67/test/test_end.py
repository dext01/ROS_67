import cv2
import numpy as np
import pytest

from autorace_67.end import EndSection


DRIVE = (0.18, 0.12)


def scene(*, arm=None, line=False, finish=False, wrong_pivot=False):
    height, width = 240, 320
    img = np.full((height, width, 3), 60, np.uint8)
    cv2.line(img, (0, 238), (132, 112), (0, 210, 230), 3)
    cv2.line(img, (319, 238), (202, 112), (210, 210, 210), 3)
    if line:
        cv2.rectangle(img, (66, 174), (256, 182), (220, 220, 220), -1)
    if arm == 'closed':
        cv2.rectangle(img, (108, 117), (212, 122), (225, 225, 225), -1)
        for x in (115, 145, 177, 201):
            cv2.rectangle(img, (x, 117), (x + 5, 122), (15, 25, 225), -1)
    if arm == 'raised':
        x = 90 if wrong_pivot else 205
        cv2.rectangle(img, (x, 48), (x + 6, 123), (225, 225, 225), -1)
        for y in (54, 83, 115):
            cv2.rectangle(img, (x, y), (x + 6, y + 5), (15, 25, 225), -1)
    if finish:
        for index in range(10):
            x = 100 + 12 * index
            y = 172 + 7 * (index % 2)
            cv2.rectangle(img, (x, y), (x + 11, y + 6), (225, 225, 225), -1)
    return img


def open_gate(section):
    assert section.step(scene(arm='closed', line=True), 5, 0, 0.0, DRIVE)[:3] == (
        'GATE_WAIT', 0, 0)
    for i in range(1, 4):
        result = section.step(scene(arm='raised', line=True), 5, 0, i * 0.1, DRIVE)
    assert result[:2] == ('GATE_PASS', 0.12)


def test_closed_stopped_and_raised_in_that_order():
    section = EndSection()
    assert section.step(scene(), 1, 0.12, 0, DRIVE)[0] == 'GATE_APPROACH'
    sec = 0.0
    for _ in range(4):
        sec += 0.1
        assert section.step(scene(arm='raised', line=True), 1.1, 0, sec, DRIVE)[:3] == (
            'GATE_WAIT', 0, 0)
    section.step(scene(arm='closed', line=True), 1.1, 0, sec + 0.1, DRIVE)
    sec += 0.1
    for frame in [scene(), None, scene(line=True), scene(arm='raised', wrong_pivot=True)] * 4:
        sec += 0.1
        assert section.step(frame, 1.1, 0, sec, DRIVE)[:3] == ('GATE_WAIT', 0, 0)
    # A single flicker and repeated/out-of-order frames must not release the car.
    raised = scene(arm='raised', line=True)
    for _ in range(5):
        assert section.step(raised, 1.1, 0, sec, DRIVE)[1] == 0
    for i in range(1, 3):
        assert section.step(raised, 1.1, 0, sec + i * 0.1, DRIVE)[1] == 0
    assert section.step(raised, 1.1, 0, sec + 0.3, DRIVE)[1] > 0
    assert section.step(scene(arm='closed'), 1.3, 0.1, sec + 0.4, DRIVE)[:3] == (
        'GATE_WAIT', 0, 0)


def test_finish_marking_odometry_and_measured_stop():
    section = EndSection(finish_min_m=1.5, finish_roll_m=0.32)
    open_gate(section)
    for i in range(4, 9):
        assert section.step(scene(finish=True), 5.2, 0.13, 0.1 * i, DRIVE)[0] == 'GATE_PASS'
    assert section.step(scene(finish=True), 6.0, 0.13, 0.9, DRIVE)[0] == 'FINISH_APPROACH'
    assert section.step(scene(line=True), 6.6, 0.13, 1.0, DRIVE)[0] == 'FINISH_APPROACH'
    assert section.step(scene(finish=True), 6.70, 0.13, 1.1, DRIVE)[0] == 'FINISH_APPROACH'
    assert section.step(scene(finish=True), 6.71, 0.13, 1.2, DRIVE)[0] == 'FINISH_CROSS'
    assert section.step(scene(), 7.01, 0.1, 1.3, DRIVE)[1] == 0.08
    assert section.step(scene(), 7.03, 0.1, 1.4, DRIVE) == ('FINISH_STOP', 0, 0, False)
    assert section.step(scene(), 7.04, 0, 1.5, DRIVE)[3] is False
    assert section.step(scene(), 7.04, 0, 1.8, DRIVE) == ('FINISHED', 0, 0, True)
    assert section.step(scene(), 7.04, 0, 2.0, DRIVE) == ('FINISHED', 0, 0, True)


@pytest.mark.parametrize('bad', [None, (float('nan'), 0)])
def test_missing_lane_stops_motion(bad):
    assert EndSection().step(scene(), 0, 0, 0, bad)[1:3] == (0, 0)


def test_odometry_confirms_second_hairpin_even_across_angle_wrap():
    section = EndSection()
    open_gate(section)
    for i, yaw in enumerate([2.4, 2.4, 2.4, -2.9, -2.1], start=4):
        assert section.step(scene(finish=True), 7.0, 0.1, 0.1 * i,
                            DRIVE, yaw_rad=yaw)[0] == 'FINISH_APPROACH'
    for i in [9, 10]:
        result = section.step(scene(finish=True), 7.1, 0.1, i * 0.1, DRIVE, yaw_rad=-1.5)
    assert result[0] == 'FINISH_CROSS'
    assert section.step(scene(), 7.56, 0.08, 1.1, DRIVE)[0] == 'FINISH_CROSS'
    assert section.step(scene(), 7.59, 0.08, 1.2, DRIVE)[0] == 'FINISH_STOP'


def test_dark_bar_veto_including_return_at_distance_boundary():
    from autorace_67.end import _bar_across_lane
    section = EndSection(gate_bar_check=True)
    open_gate(section)
    img = np.full((240, 320, 3), 190, np.uint8)
    img[111:127, 80:300] = (20, 26, 38)
    img[92:112, 130:146] = (15, 18, 230)
    assert _bar_across_lane(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    assert section.step(img, 5.86, .09, .4, DRIVE)[:3] == ('GATE_WAIT', 0., 0.)
    for i in range(8):
        assert section.step(img, 5.86, 0., .5+i*.1, DRIVE)[1] == 0.


def test_gate_background_cannot_open_passage():
    section = EndSection(gate_bar_check=True)
    section.step(scene(arm='closed', line=True), 0., 0., 0., DRIVE)
    for i in range(1, 7):
        img = scene(arm='raised', wrong_pivot=True) if i < 4 else scene()
        assert section.step(img, 0., 0., i/10, DRIVE)[:3] == ('GATE_WAIT', 0., 0.)
