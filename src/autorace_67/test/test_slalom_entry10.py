"""Regression for the first corner and the sensor shutdown on №10."""
import math
import threading
import time
from types import SimpleNamespace as NS
import pytest
import test_restart as sim
from autorace_67.control import slalom_scan_fault
from autorace_67.slalom import BoxTracker, SlalomPath, close_pair
from robocar_panel import RobotController


@pytest.mark.parametrize("side", [1, -1])
def test_oblique_first_box_into_slalom(monkeypatch, side):
    m = sim.mission_at_construction(monkeypatch)
    trace = []
    step = m.step
    def record(*args):
        v, w = step(*args)
        if m.diag.get("entry_align"):
            trace.append((v,w))
        return v,w
    monkeypatch.setattr(m, "step", record)
    stages, gap, stops, _ = sim.drive_mission(
        m, side, (.29,.78,1.46), lat0=.03*side, heading0=-.39*side)
    assert trace and trace[0][0] <= .02 and trace[0][1]*side > .20
    assert stages[-1] == "TO_PARKING" and gap > .025 and not stops


@pytest.mark.parametrize("delay", [5.4, 11.0])
def test_first_box_delay(monkeypatch, delay):
    m = sim.mission_at_construction(monkeypatch)
    step = m.step
    samples = []

    def hold(*args):
        cmd = step(*args)
        if m.diag.get("entry_align"):
            samples.append(args[3])
            if args[3] - samples[0] < delay:
                return 0., 0.
        return cmd

    monkeypatch.setattr(m, "step", hold)

    def run():
        return sim.drive_mission(m, 1, (.29, .78, 1.46), lat0=.03, heading0=-.39)

    if delay > 10:
        with pytest.raises(RuntimeError, match="slalom entry timeout"):
            run()
        assert 9.85 <= samples[-1] - samples[0] <= 10.01
    else:
        stages, gap, stops, _ = run()
        assert 5 < samples[-1] - samples[0] <= 10
        assert stages[-1] == "TO_PARKING" and gap > .025 and not stops


def test_logged_ray_remains_a_stop():
    scan = NS(ranges=[math.inf]*720, angle_min=-math.pi,
              angle_increment=math.pi/360, range_min=.05, range_max=12.)
    scan.ranges[-19] = .348
    for speed in (.018, .082):
        assert slalom_scan_fault(scan,math.pi,-.13,speed,.3) == 'obstacle'


def test_shortcut_requires_opposing_supported_faces():
    first,second=(.32,-.30,-.12,17),(.81,.08,.26,12)
    assert close_pair((first,second),1,-.39)
    assert not close_pair((first,second),1,.39)
    assert not close_pair((first,second),1,0.)
    assert not close_pair((first,second[:3]+(3,)),1,-.39)
    assert not close_pair((first,(.81,-.32,-.13,12)),1,-.39)
    assert not close_pair([],None,-.39)


def test_alignment_releases_and_does_not_affect_second_box():
    t=BoxTracker(1)
    t.seed(0,.29,-.128)
    path=SlalomPath(t,0.,0.)
    assert path.align_entry(0.,.0,-.39)
    assert path.align_entry(.03,.0,.02)
    assert not path.align_entry(.05,.0,.26)
    assert not path.align_entry(.52,.0,-.36)


def test_roll_during_shutdown_does_not_start_or_clear_result():
    c=RobotController(demo=True)
    c.start_stack()
    assert c.run_odom_check()['ok']
    before=c.guard.qualified_until
    c.demo=False
    entered,release=threading.Event(),threading.Event()
    def stop(**kwargs):
        entered.set()
        release.wait(3)
        return {'ok':True}
    c.guard.stop=stop
    c._ros_cmd=lambda *a,**kw:(0,'')
    t=threading.Thread(target=c.stop_stack)
    t.start()
    try:
        assert entered.wait(1)
        assert c.snapshot()['setup_action']=='stop_stack'
        assert not c.run_odom_check()['ok']
        assert not c.stop_stack()['ok']
        assert not c.start_stack()['ok']
        assert c.guard.qualified_until==before
    finally:
        release.set()
        t.join(2)
    assert not c.snapshot()['windows'] and c.snapshot()['setup_action'] is None


def test_shutdown_during_roll_and_exception_cleanup():
    c=RobotController(demo=True)
    c.start_stack()
    def simulate_roll():
        assert not c.stop_stack()['ok']
        assert c.emergency_stop()['ok']
        raise ValueError('interrupted')
    c._measure=simulate_roll
    with pytest.raises(ValueError, match="interrupted"):
        c.run_odom_check()
    assert c.stop_stack()['ok']


def test_human_readable_missing_status():
    c=RobotController(demo=True)
    c.start_stack()
    c.demo=False
    c.state['ap']['received']=time.monotonic()
    c._ros_cmd=lambda *a,**kw:(1,'{"ok":false,"reason":"no_ap_status"}')
    result=c.run_odom_check()
    assert not result['ok'] and result['code']=='no_ap_status'
    assert 'Pixhawk' in result['reason'] and not c.guard.qualified_until
