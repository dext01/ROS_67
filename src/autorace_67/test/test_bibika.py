from pathlib import Path
from types import SimpleNamespace as NS
import math
import cv2
import numpy as np
import pytest
import yaml
from nav_msgs.msg import Odometry
from autorace_67.start import StartSection
from autorace_67.bibika import TrackMission

def fixture():
    root=Path(__file__).parents[1]/'config'
    cfg=yaml.safe_load((root/'bibika10.yaml').read_text())
    profile=yaml.safe_load((root/'robocar10.yaml').read_text())['lane_control']['ros__parameters']
    assert cfg['speed_sprint']==profile['sprint_mps']==profile['max_linear_mps']==.30
    m=TrackMission(cfg,StartSection(light_roi=profile['light_roi'],stop_frames=3))
    m.od=Odometry()
    m.od.pose.pose.orientation.w=1.
    m.mode=15
    scan=NS(ranges=[2.]*360,range_min=.05,range_max=10.,angle_min=-math.pi,angle_increment=math.pi/180)
    def step(i,x=0.,stripes=False,visible=True):
        frame=np.full((480,640,3),220,np.uint8)
        cv2.fillConvexPoly(frame,np.array([[320,209],[639,298],[639,479],[0,479],[0,298]]), (65,65,65))
        cv2.circle(frame,(90,223),7,(0,0,255) if i<4 else (0,255,0),-1)
        if stripes:
            for y in range(340,440,20):
                frame[y:y+9,175:465]=(0,210,230)
        m.od.pose.pose.position.x=float(x)
        return m.step(frame,NS(**vars(scan)),NS(speed=0.),1+i*.1,(0.,0.) if visible else None,None,math.pi)
    return m,scan,step

def test_light_brake_and_hold():
    m,scan,step=fixture()
    for i in range(6):
        assert step(i)==(0.,0.)
    assert step(6)[0]==.30
    for i in range(7,88):
        step(i,(i-6)*.03)
    assert step(88,2.44,True)[0]==.10
    assert step(89,2.51)[0]==.10
    for i in range(90,103):
        step(i,2.52+.01*(i-90))
    assert m.command==(0.,0.) and m.stage=='5 полос'
    m.mode=4
    for i in range(103,120):
        assert step(i,2.64,visible=False)==(0.,0.)
    for i in range(120,123):
        step(i,2.64)
    assert m.stage=='BUMPS_ZIGZAG'

def test_no_go_on_green_alone():
    m,scan,step=fixture()
    for i in range(10,18):
        assert step(i)==(0.,0.)

def test_obstacle_stops():
    m,scan,step=fixture()
    for i in range(7):
        step(i)
    scan.ranges=[.30]*360
    assert step(7)==(0.,0.)
    assert m.stage=='mission_stop'


@pytest.mark.parametrize('name', ['bumps','slalom','to_parking','parking','gate','finish'])
def test_synthetic_stage_entry(name,monkeypatch):
    from autorace_67 import bibika
    def select(**kw):
        kw['start_stage']=name
        return NS(**kw)
    monkeypatch.setattr(bibika,'SimpleNamespace',select)
    m,scan,step=fixture()
    for i in range(10):
        v,w=step(i)
        assert math.isfinite(w) and abs(v)<=.30 and abs(w)<=.85
    assert m.stage not in ('wait_green','mission_stop','finished')

@pytest.mark.parametrize('seen,expected',[(1.47,2.70),(2.296,2.70),(2.44,2.72),(2.61,2.72),(None,2.64)])
def test_pitch_bounded_stop(seen,expected):
    m,_,_=fixture()
    assert m.stripe_target(seen)==pytest.approx(expected)

@pytest.mark.parametrize('y',[290,345,444])
def test_shifted_bands(y):
    from autorace_67.vision_track import detect_stripes
    m,_,_=fixture()
    f=np.zeros((480,640,3),np.uint8)
    for k in (0,15):
        f[y+k:y+k+8,185:452]=(0,220,240)
    assert detect_stripes(f,m.cfg)[0]

def test_no_restart_if_lane_absent():
    m,_,_=fixture()
    m.now=0.
    m.mode=4
    m.measured_speed=0.
    m.lane_visible=False
    it=m.stripe_pause()
    for i in range(31):
        m.now=.1*i
        assert next(it)==('5 полос',0.,0.)
    m.now=3.2
    with pytest.raises(RuntimeError,match='lane missing'):
        next(it)


def test_stripe_confirmation(capsys):
    m, _, step = fixture()
    for i in range(7):
        step(i)
    for i in range(7, 57):
        step(i, (i-6)*.03)
    assert step(57,1.53,True)[0] == .10
    step(58,1.54)
    step(59,1.55,True)
    assert 'Подтверждена' not in capsys.readouterr().out
    step(60,1.56,True)
    assert 'Подтверждена' in capsys.readouterr().out


@pytest.mark.parametrize('y',[290,310,335,370,415,440])
def test_one_bar_is_not_zone(y):
    from autorace_67.vision_track import detect_stripes
    m,_,_=fixture()
    f=np.zeros((480,640,3),np.uint8)
    f[y:y+18,100:530]=(0,220,240)
    assert not detect_stripes(f,m.cfg)[0]


def test_gate_line_not_checkerboard():
    from autorace_67.vision_track import detect_white_stopline
    m,_,_=fixture()
    f=np.zeros((480,640,3),np.uint8)
    f[355:375,210:280]=255
    f[355:375,350:420]=255
    assert not detect_white_stopline(f,m.cfg)[0]
    f[355:375,280:350]=255
    assert detect_white_stopline(f,m.cfg)[0]


def test_curve_no_road_no_boost():
    from autorace_67.vision_track import curve_consensus
    mission, _, _ = fixture()
    result, stable = curve_consensus(np.full((480,640,3),220,np.uint8),mission.cfg,1.)
    assert result[0] is None and not stable


def test_curve_outlier_blocks_speedup(monkeypatch):
    from autorace_67 import vision_track
    def trial(frame,cfg,lane_scale,row_offset=0):
        return {0:.7,-6:.12,6:.13}[row_offset],[],[],[(300,260),(300,275)]
    monkeypatch.setattr(vision_track,'detect_lane_road',trial)
    result, stable = vision_track.curve_consensus(None,{},1.)
    assert result[0] == .13 and not stable


def test_bumps_brief_blind_frame_uses_gyro_hold(monkeypatch):
    from autorace_67 import bibika
    def select(**kw):
        kw['start_stage'] = 'bumps'
        return NS(**kw)
    monkeypatch.setattr(bibika, 'SimpleNamespace', select)
    m, scan, step = fixture()
    for i in range(7):
        step(i)
    blank = np.full((480, 640, 3), 220, np.uint8)
    v, w = m.step(blank, scan, NS(speed=0.1), 1.8, None, None, math.pi)
    assert math.isfinite(v) and math.isfinite(w) and m.stage == 'BUMPS_ZIGZAG'


@pytest.mark.parametrize('box_y,expected_side', [(-0.14, 'L'), (0.14, 'R')])
def test_slalom_gap_adapts_to_either_box_side(box_y, expected_side):
    from autorace_67.bibika import compute_slalom_gap
    pts = np.array([[0.45, box_y + dy] for dy in (-0.06, -0.02, 0.02, 0.06)], dtype=np.float32)
    v_ref, info = compute_slalom_gap(pts, 0.0, 0.0)
    assert info is not None and info[2] == expected_side
    assert (v_ref > 0) == (expected_side == 'L')


def test_glare_spike_clamp_and_convergence():
    m, _, _ = fixture()
    # One-frame glare spike from 0.05 to 0.85 is damped (0.05 + 0.55*0.35 = 0.2425)
    damped = m._smooth_err(0.85, 0.05)
    assert damped == pytest.approx(0.2425)
    # Sustained real turn converges cleanly
    e = 0.05
    for _ in range(5):
        e = m._smooth_err(0.85, e)
    assert e > 0.75


def test_dual_horizon_fallback_on_lower_road():
    from autorace_67.vision_track import detect_lane_road
    m, _, _ = fixture()
    # Road strip exists only around y=355..380 (below row_shift=-25 max row 345, inside row_shift=0 row 370)
    frame = np.full((480, 640, 3), 220, np.uint8)
    frame[355:380, 140:500] = (65, 65, 65)
    err, pts_l, pts_r, _ = detect_lane_road(frame, m.cfg, straight_mode=False)
    assert err is not None and abs(err) < 0.05 and pts_l and pts_r


@pytest.mark.parametrize('sides', ['LRL', 'RLR'])
def test_slalom_progress(sides):
    from autorace_67.bibika import SlalomProgress
    progress = SlalomProgress()
    for i, side in enumerate(sides):
        pos = .55 + .3 * i
        for t in (0., .1):
            assert not progress.update(i + t, pos - .35, (.35, 0., side))
        assert not progress.update(i + .3, pos - .2, None)
        assert not progress.update(i + .4, pos - .1, None)
    assert len(progress.passes) == 3
    assert not progress.update(3., 1.04, None)
    assert not progress.update(3.2, 1.49, (.2, 0., sides[-1]))
    assert not progress.update(3.3, 1.50, None)
    assert progress.update(3.7, 1.55, None)


def test_one_box_and_side_jitter_do_not_end_slalom():
    from autorace_67.bibika import SlalomProgress
    p = SlalomProgress()
    for i, side in enumerate('LLRRLL'):
        assert not p.update(.1 * i, .01 * i, (.54 - .01 * i, 0., side))
    assert len(p.passes) == 1
    assert not p.update(3., 1.5, None)
    assert not p.update(4., 1.6, None)


def test_axle_projection_rejects_lateral_jitter():
    m, _, step = fixture()
    for i in range(7):
        step(i)
    for i in range(7, 95):
        m.od.pose.pose.position.y = .015 * (-1) ** i
        step(i, (i - 6) * .028)
    assert m.stage == 'SPRINT_STRIPES'
    assert step(95, 2.64) == (0., 0.)
    assert m.stage == '5 полос'


def test_sprint_limits_and_reduced_approach():
    m, scan, step = fixture()
    for i in range(7):
        step(i)
    assert step(7, .5)[0] == .30
    scan.ranges = [.55] * 360
    assert step(8, .6)[0] == .1
    scan.ranges = [2.] * 360
    assert step(9, 2.21)[0] == .1



def test_exit_does_not_turn_on_bars_or_one_glare_frame():
    m,_,_=fixture()
    for bars,stable in [(True,True)]*6+[(False,False),(False,True),(False,True)]:
        assert m.exit_steering(bars,stable,.6,0.,0.,.09,.12)==0.
    assert not m.exit_tracking
    assert m.exit_steering(False,True,.6,0.,0.,.02,.15)==pytest.approx(.048)
    assert m.exit_steering(False,True,.6,0.,0.,0.,.15)==0.
    assert m.exit_steering(False,True,-.3,0.,0.,.09,.2)<0.


def test_exit_rejects_unconfirmed_lane():
    m,_,_=fixture()
    with pytest.raises(RuntimeError,match='unconfirmed lane'):
        m.exit_steering(True,False,.5,0.,0.,.09,.49)


def setup_bumps(monkeypatch):
    from autorace_67 import bibika

    def bumps(**kwargs):
        kwargs['start_stage'] = 'bumps'
        return NS(**kwargs)

    monkeypatch.setattr(bibika, 'SimpleNamespace', bumps)
    monkeypatch.setattr(bibika, 'curve_consensus', lambda *_: ((.06, [], [], []), True))
    mission, scan, step = fixture()
    mission.exit_tracking = True
    for i in range(7):
        step(i)
    pos = mission.od.pose.pose.position
    q = mission.od.pose.pose.orientation
    q.z, q.w = math.sin(math.pi/4), math.cos(math.pi/4)
    return mission, scan, step, pos


def test_both_bumps_then_slow_before_turn(monkeypatch):
    m, scan, step, pos = setup_bumps(monkeypatch)
    for i, s in enumerate((1.8, 2.54, 2.552, 2.82, 3.043, 3.203, 3.30), 7):
        pos.y = s
        speed, turn = step(i)
        assert speed == .18 and abs(turn) <= .18
    pos.y = 3.39
    assert step(14)[0] == .1


@pytest.mark.parametrize('condition', ['turn', 'glare', 'missing', 'close', 'no_scan', 'one_point', 'sharp'])
def test_second_bump_requires_clear_straight(monkeypatch, condition):
    from autorace_67 import bibika
    m, scan, step, pos = setup_bumps(monkeypatch)
    pos.y = 3.203
    if condition == 'turn':
        q = m.od.pose.pose.orientation
        q.z, q.w = math.sin(.95), math.cos(.95)
    elif condition == 'glare':
        monkeypatch.setattr(bibika, 'curve_consensus', lambda *_: ((.06, [], [], []), False))
    elif condition == 'close':
        scan.ranges[0] = .51
    elif condition in ('no_scan', 'one_point'):
        scan.ranges = [math.inf]*360
        if condition == 'one_point':
            scan.ranges[0] = 2.
    elif condition == 'sharp':
        m.od.twist.twist.angular.z = -1.8
    assert step(7, visible=condition != 'missing')[0] <= .10


def test_second_bump_obstacle_still_stops(monkeypatch):
    m, scan, step, pos = setup_bumps(monkeypatch)
    pos.y = 3.16
    assert step(7)[0] == .18
    scan.ranges = [.30]*360
    assert step(8) == (0., 0.)
    assert m.stage == 'mission_stop'


@pytest.mark.parametrize('stopped_at', [1.7, 3.203])
def test_bump_stall_stops_even_with_gyro_noise(monkeypatch, stopped_at):
    m, scan, step, pos = setup_bumps(monkeypatch)
    m.od.twist.twist.angular.z = .06
    for i in range(7, 27):
        pos.y = stopped_at + .001 * (-1)**i
        assert step(i)[0] == .18
    with pytest.raises(RuntimeError, match='no progress on bumps'):
        step(28)


def test_rolling_over_bumps_does_not_trigger_stall(monkeypatch):
    m, scan, step, pos = setup_bumps(monkeypatch)
    for i in range(7, 53):
        pos.y = 3.0 + .003 * (i-7)
        assert step(i)[0] == .18


def start_from(monkeypatch, name):
    from autorace_67 import bibika

    def select(**kwargs):
        return NS(**{**kwargs, "start_stage": name})

    monkeypatch.setattr(bibika, "SimpleNamespace", select)
    mission, scan, step = fixture()
    for i in range(7):
        step(i)
    return mission, scan, step


def parking_fixture(monkeypatch, bay, use_vision=False):
    from autorace_67 import bibika
    mission, _, step = start_from(monkeypatch, 'parking')
    mission.cfg['park_left_only'] = False  # Exercise both sides in automatic mode.
    pos = mission.od.pose.pose.position
    box = .94 if bay == 'left' else .49
    # Legacy trajectory tests jump 46 cm in one tick. Supply a fixed, observed
    # rectangle for those jumps. test_bay_vision exercises actual camera frames.
    divider = .69 if bay == 'left' else .74
    monkeypatch.setattr(bibika.bay_vision, "divider", lambda *_: divider - pos.x)
    def measured(self, frame, east, heading, depth, now):
        self.entrance, self.back, self.width = .18, .85, .52
        self.last_axis = self.last_back = now
    if not use_vision:
        monkeypatch.setattr(bibika.ParkingTarget, "update", measured)
    def points(*args):
        return np.array([[box + dx - pos.x, .76] for dx in np.linspace(-.09, .09, 20)])
    monkeypatch.setattr(bibika, "scan_points_robot", points)
    for i, x in enumerate((.06, .12, .18), 7):
        step(i, x)
    return mission, step


@pytest.mark.parametrize("bay,x", [("left", .29), ("right", .88)])
def test_park_deeper_and_return_to_observed_entry(monkeypatch, bay, x):
    from autorace_67 import bibika
    mission, step = parking_fixture(monkeypatch, bay)
    step(10, x-.05)
    assert mission.stage == "PARK_SEARCH"
    step(11, x)
    monkeypatch.setattr(bibika, "scan_points_robot",
                        lambda *_: np.array([[1.8, 0.]] * 9, dtype=np.float32))
    drive_step = step
    step = lambda i, x: drive_step(i+4, x)
    assert mission.stage == "PARK_PIVOT_IN"
    q = mission.od.pose.pose.orientation
    q.z, q.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
    pos = mission.od.pose.pose.position
    pos.y = .09
    step(9, x + .13)
    assert mission.stage == "PARK_DRIVE_IN"
    pos.y = .09 + .46
    assert step(10, x + .13)[0] > 0.
    pos.y = .09 + .581
    assert step(11, x + .13) == (0., 0.)
    assert mission.stage == "Парковка"
    mission.mode = 4
    pos.y += .035
    for i in range(12, 35):
        assert step(i, x + .13) == (0., 0.)
    for i in range(35, 39):
        step(i, x + .13)
    assert mission.stage == "PARK_REVERSE"
    mission.mode = 15
    pos.y = .08
    assert step(39, x + .13)[0] < 0.
    pos.y = .003
    assert step(40, x + .13)[0] > 0.
    assert mission.stage == "PARK_PIVOT_OUT"


def test_parking_dwell_counts_only_stationary_time():
    mission, _, _ = fixture()
    mission.now = 0.
    mission.mode = 4
    mission.measured_speed = .09
    wait = mission.parking_hold()
    assert next(wait)[1:] == (0., 0.)
    mission.now = .65
    mission.measured_speed = .001
    assert next(wait)[1:] == (0., 0.)
    mission.now = 2.8
    assert next(wait)[1:] == (0., 0.)
    mission.measured_speed = .06
    with pytest.raises(RuntimeError, match='parking Hold lost'):
        next(wait)


@pytest.mark.parametrize("stage", ["INNER_TO_GATE", "TO_FINISH"])
def test_return_speed_limits(stage):
    m, _, _ = fixture()
    m.measured_speed, m.lane_visible = .10, True
    pts = np.array([[1., .12], [1.2, .13]])

    def test(v=.10, w=.05, gyro=.03, error=.08, scan=pts, s=.9):
        return m.return_speed(stage, s, 0., v, w, gyro, error, scan)
    v, w = test()
    assert v == .17 and w / v == pytest.approx(.5)
    assert test(w=.19)[0] == (.12 if stage == "INNER_TO_GATE" else .10)
    assert test(w=.30)[0] == .10
    assert test(gyro=.41)[0] == .10
    assert test(error=None)[0] == .10
    assert test(scan=pts[:1])[0] == .10
    assert test(scan=np.array([[1., .1], [.60, .13]]))[0] == .10
    assert test(v=.062)[0] == .062
    if stage == "TO_FINISH":
        assert test(s=.60)[0] == .10
    m.lane_visible = False
    assert test()[0] == .10


@pytest.mark.parametrize("yaw", [0., .18, -.18])
def test_finish_both_front_wheels_and_rear_margin(monkeypatch, yaw):
    from autorace_67 import bibika
    m, scan, step = start_from(monkeypatch, "finish")
    q = m.od.pose.pose.orientation
    q.z, q.w = math.sin(yaw/2), math.cos(yaw/2)
    # Marker at 2.44. First isolated detection is ignored. After confirmation
    # the marker disappears under the nose; only odometry can close the gap.
    distances = iter([.23, None] + [d/math.cos(yaw) for d in (.30, .29, .28)])
    monkeypatch.setattr(bibika, 'detect_finish_line', lambda *_: next(distances))
    for i in range(7, 12):
        assert step(i, 2.12+(i-7)*.01)[0] > 0.
    assert 'seam=0.320' in m.stats
    # Lateral odometry cannot count as progress through the line.
    m.od.pose.pose.position.y = .08
    assert step(12, 2.39)[0] <= m.cfg['finish_approach_mps']
    assert step(13, 2.475)[0] > 0.
    if yaw:
        assert step(14, 2.49)[0] > 0.
    x = 2.44 + .036 + .0969*abs(math.sin(yaw)) + .017
    assert step(15, x) == (0., 0.) and m.stage == 'finished'
    assert x - .0969*abs(math.sin(yaw)) > 2.44 + .036
    assert x + .03 - .168*math.cos(yaw) < 2.44 - .036
    assert step(16, x+.02) == (0., 0.)


def test_finish_requires_consistency_and_forward_travel():
    from autorace_67.bibika import FinishCrossing
    line = FinishCrossing()
    for x, d in [(0., .29), (.01, None), (.02, .27), (.03, .35),
                 (.03, .35), (.03, .35), (.03, .35)]:
        line.observe(x, 0., d)
        assert line.seam is None


def test_finish_unconfirmed_is_terminal(monkeypatch):
    m, _, step = start_from(monkeypatch, 'finish')
    for i, x in enumerate((2.12, 2.15, 2.57, 2.59, 2.66, 2.97), 7):
        assert step(i, x)[0] > 0.
    assert step(13, 3.03) == (0., 0.)
    assert m.stage == 'finish_unconfirmed'
    assert step(14, 3.1) == (0., 0.)


def test_finish_rejects_green_mat_and_single_row():
    from autorace_67.vision_track import detect_finish_line
    m, _, _ = fixture()
    frame = np.full((480, 640, 3), (146, 145, 128), np.uint8)
    assert detect_finish_line(frame, m.cfg) is None
    for x in range(65, 560, 96):
        frame[285:300, x:x+48] = 220
    assert detect_finish_line(frame, m.cfg) is None


@pytest.mark.parametrize("yaw,tilt,f", [(0., .2, 204), (.16, .15, 265), (-.18, 0., 295)])
def test_projected_finish_distance(yaw, tilt, f):
    from autorace_67.vision_track import detect_finish_line
    from autorace_67.bibika import FinishCrossing
    m, _, _ = fixture()
    line = FinishCrossing()
    for distance in np.arange(.40, .21, -.01):
        def pixel(x, y):
            forward = (distance+x)*math.cos(yaw) + y*math.sin(yaw) - .065
            left = -(distance+x)*math.sin(yaw) + y*math.cos(yaw) + .00567
            z = forward*math.cos(tilt) + .103*math.sin(tilt)
            down = .103*math.cos(tilt) - forward*math.sin(tilt)
            return (320-f*left/z, 240+f*down/z)

        frame = np.full((480, 640, 3), 88, np.uint8)
        for i in range(-5, 5):
            x, y = -.036*(i % 2), .053*i
            quad = [pixel(x,y), pixel(x+.036,y), pixel(x+.036,y+.053), pixel(x,y+.053)]
            cv2.fillConvexPoly(frame, np.rint(np.array(quad)*16).astype(np.int32),
                               (215, 223, 231), lineType=cv2.LINE_AA, shift=4)
        estimate = detect_finish_line(cv2.GaussianBlur(frame, (5, 5), 1.2), m.cfg)
        line.observe(-distance, yaw, estimate)
    assert line.seam == pytest.approx(0., abs=.015)


def test_finish_rejects_overrun_and_bad_heading(monkeypatch):
    from autorace_67 import bibika
    for fault in ('overrun', 'heading'):
        m, _, step = start_from(monkeypatch, 'finish')
        values = iter([.32, .31, .30])
        monkeypatch.setattr(bibika, 'detect_finish_line', lambda *_: next(values))
        for i in range(7, 10):
            step(i, 2.12 + .01*(i-7))
        if fault == 'heading':
            q = m.od.pose.pose.orientation
            q.z, q.w = math.sin(.21), math.cos(.21)
        assert step(10, 2.56 if fault == 'overrun' else 2.16) == (0., 0.)
        assert m.stage == 'finish_unconfirmed'


def test_time_limit_even_in_parking_hold(monkeypatch):
    m, step = parking_fixture(monkeypatch, 'left')
    step(10, .29)
    q = m.od.pose.pose.orientation
    q.z, q.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
    from autorace_67 import bibika
    monkeypatch.setattr(bibika, "scan_points_robot", lambda *_: np.array([[1.8, 0.]] * 9))
    step(11, .4)
    m.od.pose.pose.position.y = .59
    assert step(2405, .4) == (0., 0.) and m.stage == "Парковка"
    assert step(2406, .4) == (0., 0.) and m.stage == "time_limit"


def exit_points():
    # The right-hand cluster is inside the lane, outside the return path.
    return np.array([[2.1, -.06], [2.2, .01], [2.1, .08],
                     [.62, -.36], [.61, -.35], [.61, -.34], [.62, -.33]])


@pytest.mark.parametrize('sign', [1., -1.])
def test_slalom_exit_ignores_only_late_side_cluster(sign):
    from autorace_67.bibika import SlalomProgress, compute_slalom_gap
    pts = exit_points() * [1., sign]
    lat = .10 * sign
    _, gap = compute_slalom_gap(pts, lat, 0.)
    assert gap is not None
    p = SlalomProgress()
    assert p.observe(0., .1, gap, pts, lat, 0.) == (False, gap)
    sides = 'LRL' if sign > 0 else 'RLR'
    p.passes = list(zip(sides, [.5, 1.1, 1.62]))
    assert p.observe(.1, 1.72, gap, pts, lat, 0.) == (False, gap)
    assert p.observe(.2, 1.78, gap, pts, lat, 0.) == (False, None)
    assert p.observe(.6, 1.91, gap, pts, lat, 0.) == (False, None)
    assert p.observe(.7, 1.93, gap, pts, lat, 0.) == (True, None)


@pytest.mark.parametrize('hit', [(.55, 0.), (.18, .18), (.70, -.24), (-.22, .13)])
def test_slalom_exit_blockage_restarts_clear_timer(hit):
    from autorace_67.bibika import SlalomProgress
    pts = exit_points()
    p = SlalomProgress()
    p.passes = list(zip('LRL', [.5, 1.1, 1.62]))
    assert not p.observe(0., 1.88, None, pts, .1, 0.)[0]
    assert not p.observe(.4, 1.93, None, np.vstack([pts, hit]), .1, 0.)[0]
    assert not p.observe(.5, 1.94, None, pts, .1, 0.)[0]
    assert not p.observe(.8, 1.96, None, pts, .1, 0.)[0]
    assert p.observe(.9, 1.97, None, pts, .1, 0.)[0]


def test_slalom_exit_needs_valid_forward_scan_and_alignment():
    from autorace_67.bibika import slalom_exit_clear
    pts = exit_points()
    for bad in (pts[:0], pts[3:], pts[:2], np.vstack([pts, [np.nan, 0.]]),
                pts * [1., 0.]):
        assert not slalom_exit_clear(bad, .10, 0.)
    assert not slalom_exit_clear(pts, .2, 0.)
    assert not slalom_exit_clear(pts, .1, .3)


def test_exit_right_edge_recovers_without_overriding_hairpin():
    m, _, _ = fixture()
    assert -.12 <= m.right_edge_turn(-.08, .02, .10, .01, 3) < 0.
    assert m.right_edge_turn(0., .04, .10, 0., 3) < 0.
    assert m.right_edge_turn(.30, .04, .10, 0., 3) == pytest.approx(.30)
    assert m.right_edge_turn(.15, .31, .10, 0., 2) == pytest.approx(.15)
    assert m.right_edge_turn(.15, .04, .10, .30, 2) == pytest.approx(.15)


def test_full_slalom_to_right_edge_only(monkeypatch):
    from autorace_67 import bibika
    from autorace_67.vision_track import detect_lane_road

    def select(**kw):
        kw['start_stage'] = 'slalom'
        return NS(**kw)

    monkeypatch.setattr(bibika, 'SimpleNamespace', select)
    # Enter the real generator and pass three alternating boxes. Only
    # the lidar point conversion is stubbed, no changes to the gap follower.
    m, scan, step = fixture()
    pts = np.empty((0, 2))
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *args: pts)
    for i, x, side in [(6, 0., -1), (7, .01, -1), (8, .50, 1),
                        (9, .51, 1), (10, 1., -1), (11, 1.01, -1)]:
        pts = np.array([[.50, side*.16 + dy] for dy in (-.04, -.01, .01, .04)])
        if i == 6:
            for j in range(6):
                step(j)
        step(i, x)
        assert m.stage == 'SLALOM_BOXES'
    m.od.pose.pose.position.y = .10
    pts = exit_points()
    for i in range(12, 17):
        step(i, 1.69 + (i-12)*.02)
        assert m.stage == 'SLALOM_BOXES'
    # Only the right edge remains in view. Its projected centre lies
    # to the right of the camera axis. The old hard left bias was +.05.
    frame = np.full((480, 640, 3), 220, np.uint8)
    for y in range(225, 480):
        right = int(350 + 186 + 3.63 * (y - m.cfg['row_shift_px'] - 260))
        frame[y, :right] = 65
    err, left, right, _ = detect_lane_road(frame, m.cfg)
    assert err < 0 and not left and len(right) >= 2
    m.od.pose.pose.position.x = 1.82
    v, w = m.step(frame, scan, NS(speed=.08), 2.7, (err, 0.), None, math.pi)
    assert m.stage == 'TO_PARKING' and 0 < v <= .10 and -.35 <= w < 0.


def box_three_scene(sign=1.):
    passes = [('L', .51), ('R', 1.03), ('L', 1.56)]
    if sign < 0:
        passes = [('R' if side == 'L' else 'L', x) for side, x in passes]
    pts = np.array([[.172, -.144], [.174, -.147], [.176, -.151],
                    [.18, -.16], [.19, -.19], [-.16, .19]]) * [1., sign]
    gap = (.21, -.15 * sign, passes[-1][0])
    return [-.111 * sign, pts, passes, gap, 1.35, .02 * sign, .30 * sign]


@pytest.mark.parametrize('sign', [1., -1.])
def test_corner_unwind_is_symmetric_monotone_and_never_steers_away_faster(sign):
    from autorace_67.bibika import third_box_turn
    args = box_three_scene(sign)
    assert third_box_turn(*args) == 0.
    turns = []
    for clearance in (.145, .15, .16, .17, .18, .19):
        args[1][:5, 1] = -sign * clearance
        turns.append(-sign * third_box_turn(*args))
    assert turns == sorted(turns)
    assert turns[0] == 0. and turns[-1] == pytest.approx(.111)


@pytest.mark.parametrize('field,value', [
    (0, .15), (2, []), (2, [('L', .51), ('R', 1.03)]), (3, None),
    (3, (.21, .15, 'R')), (3, (.21, .15, 'L')), (3, (.34, -.15, 'L')),
    (3, (.11, -.15, 'L')), (4, 1.6), (5, .12), (6, -.2), (6, .6)
])
def test_corner_unwind_is_limited_to_third_box_approach(field, value):
    from autorace_67.bibika import third_box_turn
    args = box_three_scene()
    args[field] = value
    assert third_box_turn(*args) == args[0]


@pytest.mark.parametrize('extra', [[.16, -.12], [.16, 0.], [-.14, .15], [.25, .15]])
def test_corner_unwind_leaves_conflicts_to_safety_checks(extra):
    from autorace_67.bibika import third_box_turn
    args = box_three_scene()
    args[1] = np.vstack([args[1], extra])
    assert third_box_turn(*args) == args[0]


def test_corner_unwind_needs_cluster():
    from autorace_67.bibika import third_box_turn
    args = box_three_scene()
    args[1] = args[1][:2]
    assert third_box_turn(*args) == args[0]


def test_corner_unwind_does_not_remove_forward_stop():
    from autorace_67.bibika import third_box_turn
    from autorace_67.control import slalom_scan_fault
    args = box_three_scene()
    _, scan, _ = fixture()
    scan.ranges[0] = .30
    turn = third_box_turn(*args)
    assert slalom_scan_fault(scan, math.pi, -.13, .082, turn) == 'obstacle'


def test_sprint_finite_rays_through_lane_and_near_veto():
    m, scan, step = fixture()
    for i in range(7):
        step(i)
    # The wall returns are 4 m away. None are within 17 cm of the centre.
    scan.ranges = [math.inf] * 360
    for angle in (-10, -9, -4, 4, 9, 10):
        scan.ranges[angle] = 4.
    assert step(7, .8)[0] == .30
    scan.ranges[14] = .65  # x=0.501, y=0.157 inside the safety rectangle
    assert step(8, .85)[0] == .10
    scan.ranges[14] = math.inf
    assert step(9, 2.21)[0] == .10


@pytest.mark.parametrize("angles", [(), (0,), (-10, -9, 9, 10),
                                    (-10, -9, -4, 4, 9), (-4, 4, 9, 10)])
def test_sprint_insufficient_coverage(angles):
    from autorace_67.bibika import scan_points_robot, sprint_clear
    _, scan, _ = fixture()
    scan.ranges = [math.inf] * 360
    scan.ranges[0] = math.nan
    for a in angles:
        scan.ranges[a] = 4.
    assert not sprint_clear(scan_points_robot(scan), -.13)


def test_sprint_clock_counts_braking_but_excludes_hold_pause(capsys):
    m, _, step = fixture()
    for i in range(7):
        step(i)
    step(7, .15)
    step(8, .17)  # first gate at t=1.75
    for i in range(9, 126):
        step(i, .17 + (i-8)*.021)
    assert step(126, 2.65) == (0., 0.)
    assert 'gate_to_hold_s' not in m.stats
    for i in range(127, 131):
        step(i, 2.67)
    m.mode = 4
    for i in range(131, 144):
        step(i, 2.68)
    assert 'settled_axle=2.680 gate_to_hold_s=12.35' in capsys.readouterr().out


@pytest.mark.parametrize('sign', [1., -1.])
def test_third_corner_prevents_early_return_before_protective_stop(sign):
    from autorace_67.bibika import third_box_turn, scan_points_robot
    from autorace_67.control import slalom_scan_fault
    # Thirteen rays on the corner from the 15:54:58 stop, and its reflection.
    scan = NS(angle_min=-math.pi, angle_increment=2*math.pi/719,
              range_min=.05, range_max=16., ranges=[3.]*720)
    scan.ranges[660:673] = [.349, .349, .348, .3475, .3475] + [.347]*5 + [.346, .346, .3445]
    if sign < 0:
        scan.ranges.reverse()
    pts = scan_points_robot(scan)
    passes = box_three_scene(sign)[2]
    gap = (.25, -.08 * sign, passes[-1][0])
    turn = third_box_turn(-.291 * sign, pts, passes, gap, 1.34, .053 * sign, .40 * sign)
    assert turn == 0.
    assert slalom_scan_fault(scan, math.pi, -.13, .082, -.019 * sign) == 'obstacle'
    assert slalom_scan_fault(scan, math.pi, -.13, .082, turn) is None
    scan.ranges[0] = .31
    assert slalom_scan_fault(scan, math.pi, -.13, .082, turn) == 'obstacle'


@pytest.mark.parametrize('sign', [1., -1.])
def test_third_corner_anticipates_nearest_ray_with_a_diagonal_face(sign):
    from autorace_67.bibika import third_box_turn
    args = box_three_scene(sign)
    args[1] = np.array([[.353, -.157], [.351, -.166], [.35, -.18], [.34, -.195]]) * [1., sign]
    args[3] = (.389, -.08 * sign, args[2][-1][0])
    args[4:] = [1.17, -.018 * sign, .49 * sign]
    assert third_box_turn(*args) == 0.
    args[5] = .11 * sign
    assert third_box_turn(*args) == args[0]


@pytest.mark.parametrize("sign", [1, -1])
def test_first_box_needs_three_distinct_scans_and_turn_into_gap(sign):
    from autorace_67.bibika import FirstBoxApproach
    pts = np.array([[.41, -sign*y] for y in np.linspace(.08,.20,20)])
    def check(scan, t, steer=.12, visible=True):
        return entry.ready(scan, t, pts, -.31*sign, sign*steer, visible)
    entry = FirstBoxApproach()
    scan = object()
    assert not any(check(scan, i*.02) for i in range(4))
    assert not check(object(), .10)
    assert check(object(), .20)
    assert not check(object(), .30, visible=False)
    assert not check(object(), .40)
    assert not check(object(), .50)
    assert not check(object(), .60, steer=-.12)
    assert not check(object(), .70)
    assert not check(object(), .80)
    assert not check(object(), 1.1)


@pytest.mark.parametrize('occupied,expected', [(.49,.97),(.94,.43)])
def test_parking_lidar_target_and_blocked_entry(occupied, expected):
    from autorace_67.bibika import ParkingTarget
    target = ParkingTarget(fixture()[0].cfg)
    target.divider = .70
    def face(x):
        return np.array([[x+d,.76] for d in np.linspace(-.08,.08,20)])
    scan = object()
    for _ in range(5):
        assert not target.observe(scan, face(occupied-.17), .17, 0., None)
    assert target.target is None
    for x in (.18,.19):
        assert not target.observe(object(), face(occupied-x), x, 0., None)
    assert target.target == pytest.approx(expected)
    with pytest.raises(RuntimeError, match='parking bay blocked'):
        target.observe(object(), face(.14), expected-.139, 0., None)


def test_no_parking_target_without_consensus():
    from autorace_67.bibika import ParkingTarget
    target = ParkingTarget(fixture()[0].cfg)
    target.divider = .70
    with pytest.raises(RuntimeError, match='not confirmed'):
        target.observe(object(), np.empty((0,2)), .30, 0., None)


@pytest.mark.parametrize('error', [-.08, .08])
def test_parking_corrects_toward_centre_and_aligns(error):
    from autorace_67.bibika import parking_turn
    w = parking_turn(math.pi/2, error, .45)
    assert w*error > 0 and abs(w) <= .25
    assert parking_turn(math.pi/2, error, 0.) == 0.


@pytest.mark.parametrize("sign", [1., -1.])
def test_third_box_drift_and_earlier_turn(sign):
    from autorace_67.bibika import third_box_offset, third_box_approach
    passes = box_three_scene(sign)[2]
    angle = .558
    c,s = math.cos(angle),math.sin(angle)
    lane = np.array([[.39, y+.039] for y in np.linspace(-.127,.053,44)] +
                    [[x,.254] for x in np.linspace(-.15,-.073,15)])
    pts = lane @ np.array([[c,-s],[s,c]]) * [1.,sign]
    bias = third_box_offset(pts, passes, 1.17, -.039*sign, angle*sign)
    assert bias == pytest.approx(.11*sign)
    assert third_box_offset(pts[:44], passes, 1.17, -.039*sign, angle*sign) is None
    assert third_box_offset(pts, passes[:2], 1.17, -.039*sign, angle*sign) is None
    gap = (.39, -.147*sign, passes[-1][0])
    args = [passes,gap,1.17,-.149*sign,angle*sign]
    assert .05 < sign*third_box_approach(-.07*sign,pts,*args) <= .25
    for other in ([.15,0.],[-.14,.14*sign]):
        assert third_box_approach(-.07*sign,np.vstack([pts,other]),*args) == -.07*sign
    assert third_box_approach(-.07*sign,pts,passes[:2],*args[1:]) == -.07*sign


@pytest.mark.parametrize('sign', [1., -1.])
@pytest.mark.parametrize('count', [2, 3])
def test_transition_past_box_corner(sign, count):
    from autorace_67.bibika import limit_transition_turn, scan_points_robot
    from autorace_67.control import slalom_scan_fault
    # Inner edge beside the axle in the 17:24:59 stop and its mirror.
    scan = NS(angle_min=-math.pi, angle_increment=2*math.pi/719,
              range_min=.05, range_max=16., ranges=[3.]*720)
    scan.ranges[58:76] = [.3065, .3065, .3005, .3005, .295, .291, .2865,
                          .2865, .28, .2745, .2745, .2715, .268, .265,
                          .265, .264, .2625, .2625]
    if sign < 0:
        scan.ranges.reverse()
    pts = scan_points_robot(scan)
    left, right = ('L', 'R') if sign > 0 else ('R', 'L')
    passes = [(left, .49), (right, 1.), (left, 1.50)][-count:]
    turn = .261 * sign
    assert slalom_scan_fault(scan, math.pi, -.13, .062, turn) == 'obstacle'
    limited = limit_transition_turn(turn, pts, passes, 1.03, .36 * sign)
    assert limited == 0.
    assert slalom_scan_fault(scan, math.pi, -.13, .062, limited) is None
    scan.ranges[0] = .305
    assert slalom_scan_fault(scan, math.pi, -.13, .062, limited) == 'obstacle'


@pytest.mark.parametrize('sign', [1., -1.])
def test_transition_limits_only_turn_into_previous_box(sign):
    from autorace_67.bibika import limit_transition_turn
    left, right = ('L', 'R') if sign > 0 else ('R', 'L')
    passes = [(right, .5), (left, 1.)]
    pts = np.array([[.118, sign*.171], [.09, sign*.174]])
    turn = sign*.36
    limited = limit_transition_turn(turn, pts, passes, .51, sign*.19)
    assert 0. < sign * limited < .20
    assert limit_transition_turn(-turn, pts, passes, .51, sign*.19) == -turn
    assert limit_transition_turn(turn, pts, passes[:1], .51, sign*.19) == turn
    assert limit_transition_turn(turn, pts, passes, .84, sign*.19) == turn
    assert limit_transition_turn(turn, pts - [.16, 0.], passes, .67, sign*.19) == turn
    assert limit_transition_turn(turn, pts[:0], passes, .51, sign*.19) == turn


@pytest.mark.parametrize('yaw,gyro,requested,upper', [
    (74.6, .3, .35, .35), (89.5, .35, .35, .0),
    (99.1, .25, .189, -.12), (107.6, .24, .35, -.25)])
def test_bump_entry_turn_limit(yaw, gyro, requested, upper):
    mission, _, _ = fixture()
    w = mission.bump_heading(1.4, math.radians(yaw), gyro, requested, False)
    assert -.35 <= w <= upper


def test_bump_heading_releases_before_second_curve():
    m, _, _ = fixture()
    for distance in (.77, 2.9, 3.55):
        assert m.bump_heading(distance, 2.4, .3, .32, False) == .32
    assert m.bump_heading(1.6, math.pi/2, 0., .06, True) == .06
    with pytest.raises(RuntimeError, match="excess rotation"):
        m.bump_heading(1.6, 2.3, .3, .35, True)


def test_bad_curve_on_bump_does_not_keep_turning(monkeypatch):
    from autorace_67 import bibika
    m, scan, step, pos = setup_bumps(monkeypatch)
    monkeypatch.setattr(bibika, 'curve_consensus', lambda *_: ((.685, [], [], []), False))
    pos.y = 1.426
    q = m.od.pose.pose.orientation
    q.z, q.w = math.sin(math.radians(53.8)), math.cos(math.radians(53.8))
    m.od.twist.twist.angular.z = .24
    speed, turn = step(7)
    assert speed <= .10 and turn < -.25
