"""Fixed199, 13:55. The road extension and the actual blue-bay seam."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from autorace_67 import bay_vision as bv, bibika
from test_bibika import start_from
from test_parking_camera10 import profile


def test_raw_on_change_of_stage(monkeypatch):
    m, scan, _ = start_from(monkeypatch, 'to_parking')
    m.cfg['skip_parking'] = False  # Exercise the optional parking route.
    pose = m.od.pose.pose
    pose.orientation.z, pose.orientation.w = 1., 0.
    pose.position.x = -2.
    projected = np.full((480,640,3), 70, np.uint8)
    raw = np.full_like(projected, 90)
    seen = []
    monkeypatch.setattr(bv, 'divider', lambda frame, *_: seen.append(frame))
    m.step(projected, scan, NS(speed=.1), 2., (.1,0.), None, math.pi, raw_frame=raw)
    assert m.stage == 'PARK_SEARCH' and len(seen) == 1 and seen[0] is raw
    next_frame = raw.copy()
    m.step(next_frame, scan, NS(speed=.1), 2.1, (.1,0.), None, math.pi)
    assert seen[-1] is next_frame


@pytest.mark.parametrize('missing', ['none','white','yellow','blue','road','double'])
def test_road_extension_geometry(monkeypatch, missing):
    def masks(frame, fwd, side, *args, **kwargs):
        assert kwargs['with_marker']
        y, x = np.indices((side.size, fwd.size))
        bars = [75,120] if missing == 'double' else [75]
        yellow = np.zeros_like(y, dtype=bool)
        white = yellow.copy()
        for j in bars:
            white |= (abs(x-j) <= 2) & (y >= 23) & (y < 45)
            yellow |= (x >= j-10) & (x <= j) & (y >= 45) & (y < 51)
        return ((y>63) & (missing!='blue'), white & (missing!='white'),
                yellow & (missing!='yellow'), (y<45) & ~white & (missing!='road'))
    monkeypatch.setattr(bv, 'floor', masks)
    value = bv.road_marker(np.zeros((480,640,3),np.uint8), 0.,242.,195.,())
    if missing == 'none':
        assert value == pytest.approx(.60, abs=.002)
    else:
        assert value is None


@pytest.mark.parametrize('box,free,target', [(.86,'left',.45),(.42,'right',.99)])
@pytest.mark.parametrize('blue', ['hidden','initial_outlier'])
def test_choose_side_and_begin_arc(monkeypatch,box,free,target,blue):
    p = bibika.ParkingTarget(profile())
    monkeypatch.setattr(bv,'divider',lambda f,*_: .857 if blue=='initial_outlier' and f[0]==0 else None)
    monkeypatch.setattr(bv,'road_marker',lambda f,*_: .72-f[0])
    def step(e):
        pts = np.column_stack((np.linspace(box-.08,box+.08,18)-e,np.full(18,.70)))
        return p.observe(object(),pts,e,0.,[e])
    for i in range(19):
        assert not step(i/100)
    assert p.anchor=='road' and p.free==free and p.target==pytest.approx(target)
    assert not step(target-p.arc-.01)
    assert step(target-p.arc+.001)


@pytest.mark.parametrize('fault', ['conflict','drift','short','absent','two_boxes','one_scan','stale'])
def test_no_turn_from_uncertain_paint_or_scan(monkeypatch,fault):
    p = bibika.ParkingTarget(profile())
    monkeypatch.setattr(bv,'divider',lambda f,*_: .82-f[0] if fault=='conflict' else None)
    def marker(frame,*args):
        e=frame[0]
        if fault=='absent' or (fault=='short' and e<.23) or (fault in ('stale','conflict') and e>.10):
            return None
        return .72-e+(.6*e if fault=='drift' else 0.)
    monkeypatch.setattr(bv,'road_marker',marker)
    scan=object()
    def step(e):
        x=np.linspace(.78, .96, 18)
        if fault=='two_boxes':
            x=np.r_[x, x-.54]
        pts=np.column_stack((x-e,np.full(len(x),.70)))
        return p.observe(scan if fault=='one_scan' else object(),pts,e,0.,[e])
    for i in range(28):
        assert not step(i/100) and p.target is None
    with pytest.raises(RuntimeError,match='parking markers disagree' if fault=='conflict' else 'parking'):
        step(.28)

