"""Fixed199 direct route, using the deployed YAML and mission generator."""
import math
import numpy as np
import pytest
from autorace_67 import bibika
from test_bibika import start_from


def direct(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("parking detector started on direct route")
    monkeypatch.setattr(bibika, 'ParkingTarget', forbidden)
    m, scan, step = start_from(monkeypatch, 'to_parking')
    assert m.cfg["skip_parking"] is True and m.cfg["park_left_only"] is False
    m.od.twist.twist.linear.x = .10
    return m, scan, step


def heading(m, yaw):
    q = m.od.pose.pose.orientation
    q.z, q.w = math.sin((yaw + math.pi)/2), math.cos((yaw + math.pi)/2)


@pytest.mark.parametrize("side", [-1., 1.])
def test_direct_both_bays(monkeypatch, side):
    m, scan, step = direct(monkeypatch)
    monkeypatch.setattr(bibika, 'detect_white_stopline', lambda *a: (True, 1., 6))
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **kw:
                        (side * .60, [], [(3,4)], []) if kw.get('straight_mode') else (-.5, [], [], []))
    # A box at the near or far bay is beside the lane. Its longitudinal
    # coordinate changes with motion. It must not trigger a parking manoeuvre.
    bay = .30 if side < 0 else .82
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *a:
                        np.array([(bay+2.6+m.od.pose.pose.position.x, y)
                                  for y in (.51, .52, .53)] + [(1.8, 0.), (1.8, .1)]))
    # The turn is still mandatory even if the distance threshold has passed.
    step(7, -2.5)
    assert m.stage == 'TO_PARKING'
    heading(m, side * .14)
    for i in range(14):
        v, w = step(8+i, -2.6-i*.10)
        assert m.stage == 'INNER_TO_GATE' and 0 < v <= .10 and w*side < 0
        assert 'pass_bays' in m.diag['note']
    heading(m, 0.)
    step(23, -4.0)
    assert m.stage == 'INNER_TO_GATE' and 'pass_bays' not in m.diag['note']


def test_direct_still_stops_for_obstacle(monkeypatch):
    m, scan, step = direct(monkeypatch)
    heading(m, 0.)
    assert step(7, -2.)[0] > 0
    scan.ranges = [.20]*360
    assert step(8, -2.01) == (0., 0.)
    assert m.stage == 'mission_stop'


def test_direct_gate_closed_then_lifted(monkeypatch):
    from test_restart import FAR, boom_trace
    m, scan, step = direct(monkeypatch)
    angle = [0.]
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **k: (0., [(1,1)], [(2,2)], []))
    monkeypatch.setattr(bibika, 'detect_white_stopline', lambda *a: (True, 1., 6))
    monkeypatch.setattr(bibika, 'detect_gate_bar', lambda *a: (30, 10))
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *a: np.array(boom_trace(angle[0])+FAR))
    heading(m, 0.)
    for i,x in enumerate([-2., -3., -3.45, -4.45]):
        assert step(7+i, x)[0] > 0
        assert m.stage == 'INNER_TO_GATE'
    heading(m, -math.pi)
    m.od.twist.twist.linear.x = 0.
    for j in range(80):
        if m.stage == 'gate_wait':
            m.mode = 4
        angle[0] = min(90., max(0., (j-40)*7.5))
        command = step(11+j, -4.45)
        if m.stage == 'TO_FINISH':
            assert j >= 48
            return
        assert m.stage == 'gate_wait' and command == (0., 0.)
    pytest.fail("confirmed opening never advanced to TO_FINISH")
