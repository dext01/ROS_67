"""The auto correction is passive, local to one attempt, and shared by both projections."""
from types import SimpleNamespace
from unittest.mock import Mock
import math
import numpy as np
import pytest

from autorace_67 import start_pitch
from autorace_67.bibika import ParkingTarget
from autorace_67.node import LaneControl
from test_bibika import fixture


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.setattr(start_pitch, 'estimate',
                        lambda row,cfg: None if row is None else (row,300.,3.55))
    return start_pitch.StartPitch(fixture()[0].cfg)


@pytest.mark.parametrize("offset,expected", [(-3.,244.6),(.28,247.6),(3.1,250.6)])
def test_frames_before_lock(calibration,offset,expected):
    c = calibration
    for i in range(12):
        assert not i or i >= 10 or not c.ready(i/30)
        c.observe(c.base+offset,i/30,True)
    assert c.ready(.40) and c.value == pytest.approx(expected)
    assert not c.ready(.64) and c.status(.64)['reason'] == 'stale'


@pytest.mark.parametrize("why", ['range','lines','motion','stale','unstable'])
def test_reject_invalid_or_stale(calibration,why):
    c = calibration
    for i in range(8):
        c.observe(c.base,i*.07,True)
    assert c.ready(.5)
    c.observe({'range':c.base+6,'lines':None,'unstable':c.base+2}.get(why,c.base),
              .4 if why=='stale' else .56, why!='motion')
    assert not c.ready(.56) and c.reason == why
    for i in range(12):
        c.observe(c.base,.65+i*.07,True)
    assert c.ready(1.5)


def test_both_consumers_and_single_lock(calibration):
    c = calibration
    m = fixture()[0]
    original = m.cfg
    log = Mock()
    obj = SimpleNamespace(start_pitch=c, race=m, image_ns=1500000000,
                          travel=SimpleNamespace(speed=0.), get_logger=lambda: log,
                          get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1500000000)))
    assert LaneControl.pitch_fault(obj) == 'camera_pitch'
    for i in range(10):
        c.observe(244.65,1.+i*.05,True)
    obj.travel.speed=.03
    assert LaneControl.pitch_fault(obj)=='camera_pitch'
    obj.travel.speed=0.
    assert LaneControl.pitch_fault(obj) is None
    LaneControl.lock_pitch(obj)
    assert c.locked and c.status(120.)['delta_deg'] == pytest.approx(.709,abs=.002)
    assert original['park_horizon_px']==247.6
    assert ParkingTarget(m.cfg).horizon == 244.6
    maps=obj.road_maps
    assert maps[0].shape[:2] == (480,640)
    c.observe(None,1.55,False)
    LaneControl.lock_pitch(obj)
    assert obj.road_maps is maps and c.value==244.6
    log.info.assert_called_once()


@pytest.mark.parametrize("shape,colour", [((480,640,3),0),((480,640,3),255),((480,320,3),88)])
def test_no_marks(shape,colour):
    assert start_pitch.estimate(np.full(shape,colour,np.uint8),fixture()[0].cfg) is None


def test_current_pair_only_on_straight():
    m=fixture()[0]
    m.exit_tracking=True
    image=np.full((480,640,3),70,np.uint8)
    for y in range(235,281):
        half=3*(y-195)
        image[y,320-half-10:320-half]=(0,200,240)
        image[y,320+half:320+half+10]=235
    assert m.bump_pair(image,1.5,math.pi/2) is not None
    assert m.bump_pair(image,1.5,.2) is None
    assert m.bump_pair(image,3.1,math.pi/2) is None
    m.exit_tracking=False
    assert m.bump_pair(image,1.5,math.pi/2) is None
    m.exit_tracking=True
    image[:,:320]=70
    assert m.bump_pair(image,1.5,math.pi/2) is None

