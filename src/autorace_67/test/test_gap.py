"""Regression for №10, 28 December 10:58. No ROS or actuation."""
import pytest
import test_restart as sim
from autorace_67.slalom import BoxTracker, SlalomPath, BOX_DEPTH


@pytest.mark.parametrize('side', [-1, 1])
def test_oblique_second_corner(side):
    t = BoxTracker(side)
    path = SlalomPath(t, 0., 0., .19, hold_m=.03)
    for _ in range(3):
        for k, (x,y) in enumerate(((.830,-.532),(1.376,-.405),(1.958,-.767))):
            t.seed(k, x, side*y)
    back, front, opening, middle = t.passage(0)
    assert front-back == pytest.approx(.461)
    assert opening == pytest.approx(.127)
    assert path.reference((front+back)/2)[0] == pytest.approx(middle)
    assert path.hold_at(0) == 0 and path.hold_at(1) == pytest.approx(.03)
    assert path.passage_preview(.855) == pytest.approx(.015)
    assert path.passage_preview(1.35) == 0


def test_no_unmeasured_or_short_step_preview():
    t = BoxTracker(1)
    path = SlalomPath(t, 0., 0., .19, hold_m=.03)
    for i in range(5):
        t.seed(0, .8, -.06)
        t.seed(1, 1.18, .06)
        if i < 2:
            assert t.passage(0) is None
    assert t.passage(1) is None and path.passage_preview(.8) == 0
    assert t.too_tight(0)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('inset', [(.04,.04,0.), (0.,.04,.03), (.03,.03,.03)])
def test_40cm_open_space_with_shifted_boxes(monkeypatch, sign, inset):
    m = sim.mission_at_construction(monkeypatch)
    layout = sim.layout
    def shifted(first, faces):
        return [(x,y+first*(-1)**k*inset[k]) for k,(x,y) in enumerate(layout(first, faces))]
    monkeypatch.setattr(sim, 'layout', shifted)
    requested = []
    turn = sim.bibika.safe_slalom_turn
    def capture(scan, laser_x, linear, angular):
        requested.append(linear)
        return turn(scan, laser_x, linear, angular)
    monkeypatch.setattr(sim.bibika, 'safe_slalom_turn', capture)
    step = .40 + BOX_DEPTH
    stages, margin, stops, _ = sim.drive_mission(m, sign, (.8,.8+step,.8+2*step))
    assert stages[-1] == 'TO_PARKING'
    assert stops == 0 and margin > .008
    assert min(requested) == sim.CFG['slalom_turn_speed']
    assert requested[-1] == sim.CFG['slalom_speed']

