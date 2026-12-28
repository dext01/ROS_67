"""Controller checks using synthetic image geometry and distinct lidar frames."""
import math

import cv2
import numpy as np
import pytest

from autorace_67 import bay_vision as vision
from autorace_67.bibika import ParkingTarget
from test_bibika import fixture

def pinhole():
    """Synthetic flat projection only. The robot profile is tested separately."""
    return dict(fixture()[0].cfg, park_focal_px=215., park_horizon_px=195., park_lens=[])


BLUE = (170, 120, 70)
WHITE = (210, 210, 210)
NORTH = math.pi / 2


def paint(image, yaw, x1, x2, y1, y2, colour):
    pitch = math.atan(45. / 215.)
    corners = []
    for x, y in ((x1, y1), (x1, y2), (x2, y2), (x2, y1)):
        forward = x*math.cos(yaw) + y*math.sin(yaw) - .065
        right = x*math.sin(yaw) - y*math.cos(yaw) - .00567
        z = forward*math.cos(pitch) + .103*math.sin(pitch)
        down = .103*math.cos(pitch) - forward*math.sin(pitch)
        corners.append([round(320 + 215*right/z), round(240 + 215*down/z)])
    cv2.fillConvexPoly(image, np.int32(corners), colour)


def road(east, line=True):
    image = np.full((480, 640, 3), 65, np.uint8)
    paint(image, 0., .25, 1.28, .38, 1.05, BLUE)
    if line:
        paint(image, 0., .688-east, .712-east, .38, 1.05, WHITE)
    return image


def bay(axis=.0, entrance=.24, back=.91, missing=False):
    image = np.full((480, 640, 3), 65, np.uint8)
    paint(image, NORTH, axis-.289, axis+.289, entrance, back+.04, WHITE)
    paint(image, NORTH, axis-.26, axis+(.42 if missing else .26), entrance, back, BLUE)
    return image


@pytest.mark.parametrize('axis', [-.04, .04])
def test_both_edges_and_depth(axis):
    c, w, start, end = vision.borders(bay(axis), NORTH, 215, 195)
    assert c == pytest.approx(axis, abs=.01)
    assert w == pytest.approx(.52, abs=.015)
    assert start == pytest.approx(.24, abs=.01)
    assert end == pytest.approx(.91, abs=.035)
    assert vision.borders(bay(axis, missing=True), NORTH, 215, 195)[0] is None


def box(x):
    return np.column_stack((x + np.linspace(-.06, .06, 20), np.full(20, .72)))


@pytest.mark.parametrize('shift', [-.18, -.10, 0., .10, .18])
@pytest.mark.parametrize('sign', [-1, 1])
def test_aim_follows_paint_when_marker_moves(sign, shift):
    target = ParkingTarget(pinhole())
    for x in (.06, .12, .18, .2):
        assert not target.observe(object(), box(.70 + sign*.27 + shift - x), x, 0., road(x))
    assert target.free == ('left' if sign > 0 else 'right')
    assert target.target == pytest.approx(.70 - sign*.27, abs=.01)
    initial = target.target
    for i in range(3):
        target.update(bay(.04), initial, NORTH, .0, i*.1)
    assert target.confirmed(.21)
    assert target.target == pytest.approx(initial+.04, abs=.01)
    assert not target.confirmed(.72)


@pytest.mark.parametrize('case', ['unmarked', 'ambiguous', 'two', 'single_frame'])
def test_do_not_guess(case):
    target = ParkingTarget(pinhole())
    frozen = road(.18)
    for x in (.17, .18, .19, .20):
        points = box((.70 if case == 'ambiguous' else .95)-x)
        if case == 'two':
            points = np.vstack((points, box(.43-x)))
        image = frozen if case == 'single_frame' else road(x, case != 'unmarked')
        assert not target.observe(object(), points, x, 0., image)
    assert target.target is None
    with pytest.raises(RuntimeError, match='not visible|not confirmed'):
        target.observe(object(), np.empty((0,2)), .3, 0., frozen)


def test_centre_depth_and_rear_wheel():
    m = fixture()[0]
    p = ParkingTarget(pinhole())
    p.initial = p.target = .43
    for i in range(3):
        p.update(bay(), .43, NORTH, 0., i*.1)
    assert p.confirmed(.25)
    goal = p.stop_depth(m.cfg, .09)
    assert goal == pytest.approx((.24+.91)/2 + .0915 - .045, abs=.02)
    assert m.parking_clearance(p, .43, NORTH, goal, True)
    assert m.diag['park_wheel_m'] > .16 and m.diag['park_rear_m'] > .10
    p.entrance, p.back = .39, 1.04
    with pytest.raises(RuntimeError, match="outside paint"):
        m.parking_clearance(p, .43, NORTH, .56, True)
    with pytest.raises(RuntimeError, match="not centred"):
        m.parking_clearance(p, .51, NORTH, .65, True)


def test_no_blind_entry(monkeypatch):
    from test_park_guard import enter
    mission, step, pose, x, _ = enter(monkeypatch, 'left', use_vision=True)
    for i in range(14, 26):
        assert step(i, x) == (0., 0.)
    assert mission.stage == 'mission_stop'
    assert 'parking paint lost' in str(mission.stop_info)


def test_pivot_samples_follow_the_change_of_origin():
    m = fixture()[0]
    p = ParkingTarget(pinhole())
    p.initial = p.target = .43
    for i in range(3):
        p.update(bay(), .43, NORTH, .09, i*.1)
    assert p.confirmed(.2)
    p.rebase(.09)
    assert p.entrance == pytest.approx(.24, abs=.01)
    assert p.back == pytest.approx(.91, abs=.03)
    assert np.mean(p.starts) == pytest.approx(p.entrance)
    assert np.mean(p.ends) == pytest.approx(p.back)
    p.entrance, p.back = .30, .98
    assert p.stop_depth(m.cfg, .09) == pytest.approx(.65)
    p.waited_for_paint = True
    assert p.stop_depth(m.cfg, .09) == pytest.approx(.63)


def test_recheck_depth_of_centre_after_hold():
    m = fixture()[0]
    p = ParkingTarget(pinhole())
    p.initial = p.target = .43
    p.entrance, p.back = .27, .95
    assert m.parking_clearance(p, .43, NORTH, .58, True)
    m.stage = 'Парковка'
    with pytest.raises(RuntimeError, match='not centred'):
        m.parking_clearance(p, .43, NORTH, .58, True)


def test_far_border_at_end_of_turn():
    # At 92 cm one source pixel spans nearly 4 cm. Only a quarter of
    # the strip becomes white in the first 3 cm while the robot turns.
    data = np.ones((21,33), dtype=np.uint8)
    data[1:11, :8] = 2
    data[11:] = 2
    def detected(d=.92):
        return vision.back_paint(data == 1, data == 2, 0, 16, d, 241.76, .09363)
    assert detected()
    assert not detected(.35)
    data[5] = 0
    assert not detected()
    data[5] = 1
    data[11:] = 1
    assert not detected()


def test_no_confirmation_from_one_repeated_frame():
    target = ParkingTarget(pinhole())
    target.initial = target.target = .43
    image = bay()
    for i in range(10):
        target.update(image, .43, NORTH, 0., .1*i)
    assert not target.confirmed(.9)
    assert len(target.axes) == len(target.starts) == len(target.ends) == 1

@pytest.mark.parametrize('slope', [-.5, .5])
def test_bad_pitch_must_not_select_the_occupied_bay(monkeypatch, slope):
    p = ParkingTarget(pinhole())
    x = 0.
    monkeypatch.setattr(vision, 'divider', lambda *_: .70 + slope*x - x)
    for x in np.linspace(.01, .27, 27):
        assert not p.observe(object(), box(.45-x), float(x), 0., object())
    assert p.free is None
    x = .29
    with pytest.raises(RuntimeError, match='divider not visible'):
        p.observe(object(), box(.45-x), x, 0., object())


def test_need_parallax_for_stationary_line():
    assert not vision.stationary_divider([.12,.13,.14], [.7,.7,.7])
    assert vision.stationary_divider([.03,.08,.16], [.7,.705,.699])


def test_no10_start_projection_and_raw_parking():
    from autorace_67.roadmap import projection, view
    mission = fixture()[0]
    cfg = mission.cfg
    maps = projection(cfg)
    frame = road(.19)
    for stage in ('wait_green','PARK_SEARCH','PARK_PIVOT_IN','PARK_DRIVE_IN','Парковка'):
        assert view(frame, maps, stage) is frame
    assert view(frame, None, 'SPRINT_STRIPES') is frame
    # Raw centre seam of the real start grid is at (300,457).
    # Its estimated depth from the lens is 0.111 m.
    u,v = cv2.convertMaps(*maps, cv2.CV_32FC1)
    beta = math.atan(45./215.)
    a = .111*math.cos(beta) + .103*math.sin(beta)
    down = .103*math.cos(beta) - .111*math.sin(beta)
    y = int(round(240+215*down/a))
    assert abs(u[y,320]-300) < 4 and abs(v[y,320]-457) < 4
    assert view(frame,maps,'BUMPS_ZIGZAG').shape == frame.shape


@pytest.mark.parametrize('bad', [[0.10], [.1,320,240,0,0,-.01,0],
                                 [.10,320,240,.3,0,0,0]])
def test_bad_park_projection_rejected(bad):
    with pytest.raises(RuntimeError, match='geometry'):
        ParkingTarget(dict(fixture()[0].cfg, park_lens=bad))


def test_clipped_green_requires_housing_and_a_stop_signal():
    from autorace_67.start import StartSection, track_light
    image = np.full((480,640,3), 36, np.uint8)
    # Observed shape of the split colour rim in the first №10 sequence.
    pattern = ['.gggg..', '.ggggg.', 'g****gg', 'g****g.', 'g****..', '.gggg..']
    for row, values in enumerate(pattern):
        for col, value in enumerate(values):
            if value != '.':
                image[230+row,83+col] = (255,255,255) if value=='*' else (0,215,0)
    assert len(track_light(image,'left')[1]) == 1
    start = StartSection()
    start.track_signal, start.signal_side = True,'left'
    for i in range(8):
        assert start.step(image,0.,0.,i*.1)[0] == 'wait_green'
    image[image[:,:,1] == 36] = (155,155,155)
    assert not track_light(image,'left')[1]
