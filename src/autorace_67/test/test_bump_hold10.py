"""First ridge, №10, 14:12. Acceleration must already be qualified."""
import math

import numpy as np
import pytest

from autorace_67 import bibika
from test_bibika import setup_bumps


def hold_case(monkeypatch):
    m, scan, step, pos = setup_bumps(monkeypatch)
    m.lane_visible = True
    monkeypatch.setattr(m, "bump_pair", lambda f, *_: None if f is None else (f,))
    def run(t, d=1.68, pair=-.15, yaw=85., gyro=.01, v=.097, turn=-.07,
            stable=True, error=-.20, filtered=-.19, ranges=(1.,2.)):
        pts = np.array([(r,.01) for r in ranges]).reshape(-1,2)
        return m.first_bump_speed(t,d,pair,pts,math.radians(yaw),gyro,v,turn,
                                  stable,error,filtered)
    return m,run


def test_logged_first_ridge(monkeypatch):
    m,run = hold_case(monkeypatch)
    assert run(0.) == .097
    assert run(.1,1.58,v=.18,error=-.066,filtered=-.068) == .18
    for k in range(1,7):
        assert run(.1+.2*k,1.58+.024*k) == .18
    assert m.diag['bump_hold']
    assert run(1.5,1.73) == .097
    assert run(1.6,1.73) == .097


@pytest.mark.parametrize('invalid', [
    dict(pair=None),dict(pair=.13),dict(pair=-.19),dict(error=-.25),
    dict(filtered=.25),dict(stable=False),dict(yaw=78.),dict(gyro=.31),
    dict(turn=.24),dict(ranges=()),dict(ranges=(1.,)),dict(ranges=(.43,1.)),
    dict(d=1.5),dict(d=1.89),dict(d=2.0),dict(d=3.2),dict(t=.6)])
def test_no_renewal_after_losing_evidence(monkeypatch,invalid):
    m,run=hold_case(monkeypatch)
    assert run(.1,1.58,v=.18)==.18
    assert run(**dict({'t':.2},**invalid))==.097
    assert run(.3)==.097


def test_first_ridge_mission_still_stops(monkeypatch):
    m, scan, step, pos=setup_bumps(monkeypatch)
    pos.y=1.70
    assert step(7)[0]==.18
    monkeypatch.setattr(bibika,'curve_consensus',lambda *_: ((-.20,[],[],[]),True))
    monkeypatch.setattr(m,'bump_pair',lambda *_:(-.15,))
    m.od.pose.pose.orientation.z=math.sin(math.radians(85)/2)
    m.od.pose.pose.orientation.w=math.cos(math.radians(85)/2)
    assert step(8)[0]==.18
    assert step(9)[0]==.18 and m.diag.get("bump_hold")
    for i in range(10,27):
        step(i)
    with pytest.raises(RuntimeError,match='no progress on bumps'):
        step(28)

