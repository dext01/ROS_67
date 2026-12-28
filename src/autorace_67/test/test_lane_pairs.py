import numpy as np
import pytest
from autorace_67.vision_track import detect_lane_road

CFG = dict(target_x=320, road_red_max=158, paired_straight=True)


@pytest.mark.parametrize('pitch', [-7, 0, 7])
@pytest.mark.parametrize('center', [220, 320, 395])
def test_perspective(center, pitch):
    frame = np.full((480,640,3), 210, np.uint8)
    for y in range(240,300):
        half = 3*(y-200-pitch)
        l, r = center-half, center+half
        for start,end,color in [(l-25,r+25,50),(l-12,l,(50,190,235)),
                                (r,r+12,220),(l,r,(100,90,70))]:
            frame[y,max(0,start):min(640,end)] = color
    frame[240:300,334:337] = 255
    err, left, right, _ = detect_lane_road(frame,CFG,True)
    assert len(left) == len(right) >= 3
    assert abs(err*320-(320-center)) < 3


@pytest.mark.parametrize('value', [0,110,255])
def test_blank(value):
    frame = np.full((480,640,3), value, np.uint8)
    assert detect_lane_road(frame,CFG,True)[0] is None
