"""№10 15:04. Right-hand flag and a separate stationary stand on the left."""
import numpy as np
import pytest
from autorace_67.gate import GateWatch, stripe_on_right


def frame(dx=0, dy=0, visible=True):
    im = np.full((480,640,3), 65, np.uint8)
    im[:96] = 156
    if visible:
        x,y = 450+dx,76+dy
        im[max(0,y):y+92,x:x+52] = 218
        for k in range(4):
            top = y+22*k
            if top+10>0:
                im[max(0,top):top+10,x:x+52] = (40,30,224)
    return im


FAR=[(1.5,.08),(1.6,-.03)]
POST=[(.57,.132+.006*i) for i in range(9)]
FLAG=[(.34,-.195+i*.005) for i in range(10)]
UP=frame(26,-45)
EMPTY=frame(visible=False)
CLOSED=frame()


def closed():
    watch=GateWatch({})
    for i in range(12):
        assert not watch.update(FAR+POST+FLAG, settled=i>=9, raw=CLOSED, heading=.36)
    assert watch.saw_closed and watch.flag_v < 0 and watch.place[1]<0
    return watch


def lifted():
    w=closed()
    for dx,dy in [(10,-24),(20,-36),(26,-45)]:
        assert not w.update(FAR+POST,raw=frame(dx,dy),heading=.36)
    assert w.right.rising>=2
    return w


def test_right_lift_requires_four_clear_scans():
    w=lifted()
    assert [w.update(FAR+POST,raw=EMPTY,heading=.36) for _ in range(4)]==[False]*3+[True]


def test_disappearance_is_not_a_lift():
    w=closed()
    for _ in range(10):
        assert not w.update(FAR+POST,raw=EMPTY,red_gone=True,heading=.36)


@pytest.mark.parametrize('points,im,yaw',[
    (FAR+POST+FLAG,EMPTY,.36), (FAR+POST,UP,.36),
    (FAR+POST,frame(59,-126),.36), (FAR+POST+[(.45,0.)],EMPTY,.36),
    (FAR+POST+[(.50,-.23)],EMPTY,.36), (FAR+POST+[(.57,.09)],EMPTY,.36),
    (FAR+POST+[(.34,.149)],EMPTY,.36), (FAR+POST,EMPTY,0.),
    (FAR+POST,EMPTY,-.36), (FAR+POST,np.zeros_like(EMPTY),.36),
    (POST,EMPTY,.36), ([],EMPTY,.36), (FAR+POST,None,.36)])
def test_uncertain_or_blocked_stays_stopped(points,im,yaw):
    w=lifted()
    for _ in range(8):
        assert not w.update(points,raw=im,heading=yaw)


def test_solid_red_is_not_a_flag():
    im=EMPTY.copy()
    im[60:170,440:512]=(20,5,205)
    assert stripe_on_right(im)[0] is None
