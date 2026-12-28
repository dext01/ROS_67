"""Контроль въезда по глубине, боковому габариту и последовательности сканов."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from autorace_67 import bibika
from autorace_67.reasons import describe
from test_bibika import fixture, parking_fixture


def enter(monkeypatch, bay, use_vision=False):
    mission, step = parking_fixture(monkeypatch, bay, use_vision=use_vision)
    turn = .29 if bay == 'left' else .88
    step(10, turn-.05)
    step(11, turn)
    assert mission.stage == 'PARK_PIVOT_IN'
    pose = mission.od.pose.pose
    pose.orientation.z = math.sin(math.pi/4)
    pose.orientation.w = math.cos(math.pi/4)
    pose.position.y = .09
    pts = np.array([[1.8, .01*i] for i in range(-4, 5)])
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *_: pts)
    step(13, turn+.13)
    assert mission.stage == 'PARK_DRIVE_IN'
    return mission, step, pose, turn+.13, pts


@pytest.mark.parametrize('bay', ['left', 'right'])
@pytest.mark.parametrize('distance', [.145, .42, .46, .54])
def test_front_object_does_not_complete_parking(monkeypatch, bay, distance):
    m, step, pose, x, pts = enter(monkeypatch, bay)
    pose.position.y += distance
    pts[:, 0] = .28
    assert step(14, x) == (0., 0.) and m.stage == 'mission_stop'
    assert m.stop_info['code'] == 'park_incomplete'
    assert m.stop_info['park_depth_m'] == pytest.approx(distance)
    assert 'неполный въезд' in describe('mission_stop', m.stop_info)
    pts[:, 0] = 1.8
    assert step(15, x) == (0., 0.) and m.stage == 'mission_stop'


@pytest.mark.parametrize('bay', ['left', 'right'])
def test_corner_over_divider_before_axle_limit(monkeypatch, bay):
    m, step, pose, x, _ = enter(monkeypatch, bay)
    sign = 1 if bay == 'left' else -1
    angle = math.pi/2 + .26*sign
    pose.orientation.z, pose.orientation.w = math.sin(angle/2), math.cos(angle/2)
    pose.position.y += .38
    assert step(14, x+.102*sign) == (0., 0.)
    assert m.stage == 'mission_stop' and m.stop_info['code'] == 'park_side_margin'
    assert abs(m.stop_info['park_offset_m']) < .12
    assert 'боковой' in describe('mission_stop', m.stop_info)


@pytest.mark.parametrize('bay', ['left', 'right'])
def test_recheck_before_reverse(monkeypatch, bay):
    m, step, pose, x, _ = enter(monkeypatch, bay)
    pose.position.y += .585
    assert step(14, x) == (0., 0.) and m.stage == 'Парковка'
    m.mode = 4
    pose.position.y -= .055
    for i in range(15, 45):
        assert step(i, x) == (0., 0.)
    assert m.stage == 'mission_stop' and m.stop_info['code'] == 'park_incomplete'


@pytest.mark.parametrize('bay', ['left', 'right'])
def test_soft_stop_with_depth_and_clearance(monkeypatch, bay):
    m, step, pose, x, pts = enter(monkeypatch, bay)
    pose.position.y += .57
    pts[:, 0] = .28
    assert step(14, x) == (0., 0.) and m.stage == 'Парковка'
    assert m.diag['park_margin_m'] > .13 and m.diag['park_depth_m'] == .57


@pytest.mark.parametrize('box,expected', [(.496, .97), (.931, .43)])
def test_target_requires_distinct_scans(box, expected):
    p = bibika.ParkingTarget(fixture()[0].cfg)
    p.divider = .70
    def sample(t, x):
        msg = NS(header=NS(stamp=NS(sec=8, nanosec=t)))
        pts = np.array([[box-x+d, .76] for d in np.linspace(-.03, .03, 12)])
        return p.observe(msg, pts, x, 0., None)
    for t in (10, 10, 9, 11, 11):
        assert not sample(t, .17)
    assert p.target is None and len(p.centres) == 2
    assert not sample(12, .18)
    assert p.target == pytest.approx(expected)
    if box < .7:
        assert not sample(13, .656)
    assert sample(14, expected-.139)


@pytest.mark.parametrize('occupied,free,target', [(.32, 'right', 1.02), (1.02, 'left', .48)])
def test_bend_then_aligned_divider(monkeypatch, occupied, free, target):
    p = bibika.ParkingTarget(fixture()[0].cfg)
    monkeypatch.setattr(bibika.bay_vision, 'divider', lambda frame, *_: frame[0])
    for i in range(27):
        x = i / 100.
        # The divider moves in the first oblique frames, then holds.
        line = .75 + max(0., .08 - x)
        pts = np.array([[occupied-x+d, .72] for d in np.linspace(-.07, .07, 14)])
        assert not p.observe(object(), pts, x, -.22 if x < .06 else .02, [line-x])
        if i < 18:
            assert p.target is None
    assert p.free == free and p.target == pytest.approx(target)
    x = target - p.arc + .001
    pts = np.array([[occupied-x+d, .72] for d in np.linspace(-.07, .07, 14)])
    assert p.observe(object(), pts, x, .01, [.75-x])


@pytest.mark.parametrize('bad', ['drift', 'short', 'turning', 'unmarked', 'both', 'straight', 'jump'])
def test_bend_recovery_must_not_guess(monkeypatch, bad):
    p = bibika.ParkingTarget(fixture()[0].cfg)
    monkeypatch.setattr(bibika.bay_vision, 'divider', lambda frame, *_: frame[0])
    def step(i):
        x = i / 100.
        yaw = .02 if bad == 'straight' or (i >= 7 and bad != 'turning') else -.21
        marker = .75 + max(.08 - x, 0.)
        if bad == 'drift' and i >= 10:
            marker += .55*(x-.1)
        if bad == 'jump' and i >= 14:
            marker -= .07
        d = marker-x
        if (bad == 'short' and 10 <= i <= 22) or (bad == 'unmarked' and i >= 10):
            d = None
        boxes = [.32, 1.02] if bad == 'both' else [.32]
        pts = np.array([[b-x+k, .72] for b in boxes for k in np.linspace(-.06,.06,12)])
        return p.observe(object(), pts, x, yaw, [d])
    for i in range(28):
        assert not step(i) and p.target is None
    with pytest.raises(RuntimeError, match='divider not visible|box not confirmed'):
        step(28)




@pytest.mark.parametrize('direction', [-1, 1])
def test_alignment_after_ten_centimetres(monkeypatch, direction):
    # No. 10 at 11:56:13. Heading at x=.108 was still -6.8 degrees.
    p = bibika.ParkingTarget(fixture()[0].cfg)
    monkeypatch.setattr(bibika.bay_vision, 'divider', lambda frame, *_: frame[0])
    x = [.024, .036, .048, .060, .072, .085, .097, .108, .120, .132, .143,
         .156, .167, .180, .192, .205, .218]
    yaw = [-15.1,-14.3,-13.4,-12.1,-11.1,-10.1,-8.5,-6.8,-5.1,-3.2,-1.9,
           -1.1,-.8,-.3,0.,.3,.2]
    line = [.929,.915,.903,.880,.897,.907,.902,.886,.877,.881,.878,
            .881,.897,.897,.892,.875,.876]
    for i, (east, deg, seam) in enumerate(zip(x, yaw, line)):
        angle = math.radians(deg)
        u = .88 + direction*.24 + np.linspace(-.08, .08, 14) - east
        c,s = math.cos(angle),math.sin(angle)
        pts = np.column_stack((u*c+.68*s, -u*s+.68*c))
        assert not p.observe(object(), pts, east, angle, [seam-east])
        if east < .20:
            assert p.target is None
    assert p.straight_index == 8
    assert p.free == ('left' if direction > 0 else 'right')
    assert p.divider == pytest.approx(.881, abs=.005)


@pytest.mark.parametrize('late', ['second_turn', 'too_late', 'drifting'])
def test_recovery_never_moves_the_origin(monkeypatch, late):
    p = bibika.ParkingTarget(fixture()[0].cfg)
    monkeypatch.setattr(bibika.bay_vision,'divider', lambda frame,*_:frame[0])
    def step(i):
        x = i*.01
        yaw = -.22 if i < (22 if late=='too_late' else 12) else .01
        if late == 'second_turn' and i == 15:
            yaw = -.16
        seam = (.85 if i < 12 else .76)
        if late == 'drifting' and i >= 12:
            seam -= .4*(x-.12)
        pts = np.column_stack((np.linspace(.36,.55,14)-x, np.full(14,.72)))
        return p.observe(object(), pts, x, yaw, [seam-x])
    for i in range(28):
        assert not step(i) and p.target is None
    with pytest.raises(RuntimeError, match='parking divider not visible'):
        step(28)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('case', ['stripe', 'across', 'two', 'stale', 'one_ray', 'split', 'drift'])
def test_box_next_to_white_stripe(sign,case):
    p = bibika.ParkingTarget(fixture()[0].cfg)
    p.divider = .78
    same = object()
    for i in range(8):
        offset = np.linspace(.001, .205, 15)
        if case == 'across':
            offset -= .02
        if case == 'two':
            offset = np.r_[offset, -offset]
        if case == 'one_ray':
            offset[0] = -.015
        if case == 'split':
            offset = np.r_[offset[:5], offset[-5:]]
        if case == 'drift':
            offset[-1] += .007*i
        pts = np.column_stack((.78 + sign*offset - .19, np.full(len(offset),.7)))
        assert not p.observe(same if case=='stale' else object(),pts,.19,0.,None)
        if i < 7:
            assert p.target is None
    if case == 'stripe':
        assert p.free == ('left' if sign>0 else 'right')
        assert p.target == pytest.approx(.78-sign*.27)
        with pytest.raises(RuntimeError, match='parking bay blocked'):
            p.observe(object(), np.tile([p.arc, .6], (10,1)), p.target-p.arc, 0., None)
    else:
        assert p.target is None

