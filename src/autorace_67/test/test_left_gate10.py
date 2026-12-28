"""№10 15:31 — left route selection, heading damping and visible raised tip."""
import numpy as np
import pytest
from autorace_67 import bibika, gate
from test_bibika import start_from
from test_right_gate10 import lifted, FAR, POST, FLAG, EMPTY, CLOSED, UP


@pytest.mark.parametrize("box,mark,expected", [
    (.96, .70, "PARK_PIVOT_IN"), (.43, .70, "INNER_TO_GATE"),
    (.96, None, "INNER_TO_GATE"), (.7, .70, "INNER_TO_GATE"),
    (None, .70, "INNER_TO_GATE")])
def test_first_only_route(monkeypatch, box, mark, expected):
    m, scan, step = start_from(monkeypatch,"parking")
    m.cfg.update(skip_parking=False, park_left_only=True)  # Optional first-bay route.
    pos = m.od.pose.pose.position
    monkeypatch.setattr(bibika.bay_vision, "divider", lambda *_: None if mark is None else mark-pos.x)
    monkeypatch.setattr(bibika.bay_vision, "road_marker", lambda *_: None)
    def points(*a):
        pts = [] if box is None else [(box+dx-pos.x,.7) for dx in np.linspace(-.08,.08,16)]
        return np.array(pts+[(1.75,0.),(1.7,.1)])
    monkeypatch.setattr(bibika, "scan_points_robot", points)
    for i,x in enumerate([.03,.066,.1,.14,.18,.22,.25,.27,.295],7):
        v,w = step(i,x)
        if x<.29:
            assert m.stage != "PARK_PIVOT_IN"
    assert m.stage==expected
    if expected=="INNER_TO_GATE":
        assert "pass_bays" in m.diag["note"] and abs(w) < .03
    else:
        assert w>0 and 0<v<=.06


def test_approach_anticipates_left_overshoot():
    pts=np.array([(.64,.04)]*5)
    limit=bibika.gate_approach_turn
    assert limit(.26,.014,.145,pts) < .10
    assert limit(.18,.17,.2,pts)==0
    assert limit(-.15,.2,.1,pts)==-.15
    assert limit(.23,-.2,0.,pts)==.23
    assert limit(.18,.17,.2,pts[:2])==.18


@pytest.mark.parametrize('case', ['ok','no_lidar_shift','busy','dead','closed','dark','body'])
def test_visible_tip_needs_secondary_lidar_evidence(monkeypatch,case):
    w=lifted()
    monkeypatch.setattr(gate,'high_right_arm',lambda *a:True)
    raised=EMPTY.copy()
    raised[:24,530:570]=(0,0,230)
    if case!='no_lidar_shift':
        w.travel=.098
    pts=FAR+POST
    if case=='busy':pts=pts+FLAG
    if case=='dead':pts=POST
    if case=='body':pts=pts+[(.25,0.)]
    if case=='closed':raised=CLOSED
    if case=='dark':raised=np.zeros_like(raised)
    result=[w.update(pts,raw=raised,heading=.36) for _ in range(4)]
    assert result==[False,False,False,case=='ok']


def test_clipped_tip_is_not_automatic_permission():
    from test_right_gate10 import frame
    w=lifted()
    w.travel=.1
    for im in [frame(59,-126), UP, CLOSED]*3:
        assert not w.update(FAR+POST,raw=im,heading=.36)

