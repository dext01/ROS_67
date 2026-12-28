"""Exit of the three-box section, №10, fixed199, 640x480 projected frames."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from autorace_67.bibika import SlalomExit, check_exit_lane
from autorace_67.vision_track import detect_lane_road


CFG = yaml.safe_load((Path(__file__).parents[1]/"config"/"bibika10.yaml").read_text())


def bend():
    frame = np.full((480, 640, 3), 220, np.uint8)
    cv2.fillConvexPoly(frame, np.array([[0, 0], [410, 235], [639, 279], [639, 479],
                                       [0, 479]]), (85, 85, 85))
    return frame


@pytest.mark.parametrize("width", [35, 44, 58, 74])
def test_rim_is_not_a_lane(width):
    frame = np.full((480, 640, 3), 222, np.uint8)
    frame[:, :85] = 80
    frame[:, 270:270+width] = 70
    lane = detect_lane_road(frame, CFG)
    assert lane[0] is not None
    with pytest.raises(RuntimeError, match="slalom exit rim"):
        check_exit_lane(lane)
    with pytest.raises(RuntimeError, match="slalom exit rim"):
        SlalomExit().steer(frame, CFG, 1., 1, .20, -.15, -.10, -.3)


def test_valid_single_edge_and_broad_lane():
    check_exit_lane(detect_lane_road(bend(), CFG))
    check_exit_lane((.1, [(20,345),(200,235)], [(610,345),(260,235)], [(315,345),(230,235)]))
    check_exit_lane((None, [], [], []))


def test_brake_yaw_before_overshoot():
    g = SlalomExit()
    for stamp in (1., 1., 1.4):
        assert g.steer(bend(), CFG, stamp, 1, .045, 0., -.15, -.30) == -.30
    assert g.steer(bend(), CFG, 1.5, 1, .058, 0., -.151, -.30) > -.15
    assert 0 < g.steer(bend(), CFG, 1.6, 1, .087, -.144, -.229, -.30) <= .30
    assert g.steer(bend(), CFG, 1.7, 1, .112, -.301, -.364, -.3) == .30


@pytest.mark.parametrize("side,distance", [(1,.01),(-1,.1)])
def test_earlier_boxes_and_mirrored_approach_unchanged(side, distance):
    g = SlalomExit()
    for stamp in (1.,1.1,1.2):
        assert g.steer(bend(), CFG, stamp, side, distance, -.2, -.2, -.3) == -.3
    assert not g.confirmed


def test_straight_and_yellow_do_not_trigger():
    straight = np.full((480,640,3), 75, np.uint8)
    straight[:, 490:] = 230
    yellow = bend()
    yellow[yellow[:,:,2] > 180] = (0,190,240)
    for frame in (straight, yellow):
        g = SlalomExit()
        for stamp in (1.,1.1,1.2):
            assert g.steer(frame,CFG,stamp,1,.09,-.25,-.25,-.30) == -.30
        assert not g.confirmed

