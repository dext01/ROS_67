import cv2
import numpy as np
import pytest

from autorace_67.start import StartSection, ZONE_START_M, ZONE_END_M


RED = (0, 0, 255)
AMBER = (0, 180, 255)
GREEN = (0, 255, 0)


def light(colour, centre=(240, 40)):
    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(bgr, centre, 5, colour, -1)
    return bgr


def start(section):
    section.step(light(RED), 0.0, 0.0, 0.0)
    for i in range(1, 4):
        result = section.step(light(GREEN), 0.0, 0.0, i / 15)
    assert result == ('sprint', section.sprint_mps, False)


def test_light_waits_for_stop_aspect_then_three_green_frames_in_roi():
    section = StartSection()
    both = light(AMBER)
    cv2.circle(both, (242, 64), 5, GREEN, -1)
    sequence = [light(GREEN)] * 4 + [light(RED), both, light(AMBER),
                                    light(GREEN), light(GREEN, (30, 30)), light(GREEN),
                                    light(GREEN, (210, 42)), light(GREEN)]
    for i, frame in enumerate(sequence):
        assert section.step(frame, 0, 0, i / 15) == ('wait_green', 0.0, False)
    assert section.step(light(GREEN), 0, 0, 0.9)[1] == 0
    assert section.step(light(GREEN), 0, 0, 1.0)[0] == 'sprint'


def test_odometry_hold_restarts_after_motion_and_observation_gap():
    section = StartSection()
    start(section)
    for i in range(4, 12):
        assert section.step(None, 2.65, 0.0, i / 10) == ('brake_hold', 0.0, False)
    section.step(None, 2.66, 0.02, 1.2)
    for t in (1.3, 1.5, 1.8, 2.0, 2.7, 3.0, 3.3, 3.6, 3.9, 4.1):
        assert section.step(None, 2.66, 0.0, t) == ('brake_hold', 0.0, False)
    assert section.step(None, 2.66, 0.0, 4.3) == ('brake_complete', 0.0, True)


def test_overshoot_is_reported_after_car_stops():
    section = StartSection()
    start(section)
    for i in range(4, 21):
        result = section.step(None, ZONE_END_M + 0.05, 0, i / 10)
    assert result == ('brake_missed', 0.0, True)


def test_timed_straight_with_simple_acceleration_model():
    section = StartSection()
    start(section)
    dt, speed, path = 1 / 15, 0.0, 0.0
    gate_t = stopped_t = None
    for i in range(4, 240):
        t = i * dt
        stage, limit, done = section.step(None, path, speed, t)
        if gate_t is None and path >= 0.16:
            gate_t = t
        if stopped_t is None and stage == 'brake_hold' and speed == 0:
            stopped_t = t
        if done:
            break
        next_speed = speed + np.clip(limit - speed, -0.5 * dt, 0.5 * dt)
        path += (speed + next_speed) * dt / 2
        speed = next_speed
    assert stage == 'brake_complete'
    assert ZONE_START_M <= path <= ZONE_END_M
    assert stopped_t - gate_t <= 12
    assert t - stopped_t >= 1.5 - dt  # speed tolerance is 0.01 m/s


@pytest.mark.parametrize('kwargs', [{'light_roi': (0.8, 0.2, 0.1, 0.7)},
                                    {'sprint_mps': 1.0}, {'brake_lead_m': 0.25},
                                    {'stop_frames': 0}])
def test_config(kwargs):
    with pytest.raises(ValueError):
        StartSection(**kwargs)


def test_stop_frames_debounce_ignores_stray_red_frames():
    section = StartSection(stop_frames=3)
    sequence = ([light(RED)] * 2 + [light(GREEN)] * 4 + [light(RED)]
                + [light(GREEN)] * 4)
    for i, frame in enumerate(sequence):
        assert section.step(frame, 0, 0, i / 15) == ('wait_green', 0.0, False)
    base = len(sequence)
    for i in range(3):
        assert section.step(light(RED), 0, 0, (base + i) / 15) == ('wait_green', 0.0, False)
    for i in range(2):
        assert section.step(light(GREEN), 0, 0, (base + 3 + i) / 15) == ('wait_green', 0.0, False)
    assert section.step(light(GREEN), 0, 0, (base + 5) / 15) == ('sprint', section.sprint_mps, False)


def test_green_led_with_clipped_core_and_continuous_green():
    from autorace_67.start import _light
    roi = (.122, .435, .156, .505)
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(frame, (86, 233), 3, GREEN, 1)
    frame[233, 83] = 0
    assert _light(frame, roi)[1] is not None
    section = StartSection(light_roi=roi, stop_frames=3)
    for i in range(20):
        assert section.step(frame, 0, 0, i/15)[0] == 'wait_green'
    for i, colour in enumerate([RED]*4 + [AMBER]*3 + [GREEN]*3):
        frame.fill(0)
        cv2.circle(frame, (86, 233), 4, colour, -1)
        assert section.step(frame, 0, 0, (20+i)/15)[0] == ('sprint' if i == 9 else 'wait_green')


def test_physical_colour_cycle_and_brake_approach():
    from autorace_67.start import brake_stripes
    section = StartSection(light_roi=(.115, .427, .163, .51), stop_frames=3,
                           visual_brake=True, sprint_mps=.14)
    frame = np.zeros((480, 640, 3), np.uint8)
    for i, colour in enumerate([GREEN]*5 + [RED]*3 + [AMBER]*3 + [GREEN]*3):
        cv2.circle(frame, (86, 233), 4, colour, -1)
        state, v, done = section.step(frame, 0., 0., i/15)
        assert v == (0. if i < 13 else .14)
    frame[344:354, 80:560] = AMBER
    assert not brake_stripes(frame)
    frame[415:434, 80:560] = AMBER
    assert brake_stripes(frame)
    assert section.step(frame, 1.9, .14, 1.)[1] == .14
    assert section.step(frame, 1.92, .14, 1.1)[1] == .07
    assert section.step(frame, 2.64, .07, 1.2)[:2] == ('brake_hold', 0.)


def test_small_clipped_red_led():
    from autorace_67.start import _light
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[175:179,154:158] = (30, 35, 100)
    frame[176:178,155:157] = 245
    assert _light(frame, (.21, .33, .28, .425)) == (True, None)


def test_measured_zone_configuration():
    with pytest.raises(ValueError):
        StartSection(zone_start_m=2.2, zone_end_m=2.)
    section = StartSection(zone_start_m=2., zone_end_m=2.2)
    start(section)
    assert section.brake_at_m == pytest.approx(2.02)
    for i in range(4, 25):
        state, _, _ = section.step(None, 2.08, 0., i/10)
    assert state == 'brake_complete'

@pytest.mark.parametrize('x,y', [(95,177),(180,184),(90,223)])
def test_track_signal_positions(x,y):
    s=StartSection(stop_frames=3)
    s.track_signal=True
    for i in range(10):
        f=np.full((480,640,3),200,np.uint8)
        f[y-30:y+13,x-14:x+14]=25
        red=3<=i<6
        cv2.circle(f,(x,y-15 if red else y),5,RED if red else GREEN,-1)
        if i==6:
            cv2.circle(f,(x,y-15),5,RED,-1)
        assert s.step(f,0,0,i/15)[0]==('sprint' if i==9 else 'wait_green')


def test_tiny_stop_core_and_distractor():
    s=StartSection(stop_frames=3)
    s.track_signal=True
    for i in range(9):
        f=np.full((480,640,3),195,np.uint8)
        f[150:195,92:125]=35
        cv2.circle(f,(172,136),5,RED,-1)
        y=[165,173,181][i//3]
        cv2.circle(f,(108,y),4,[RED,AMBER,GREEN][i//3],-1)
        cv2.circle(f,(108,y),1,(255,255,255),-1)
        assert s.step(f,0,0,i/30)[0]==('sprint' if i==8 else 'wait_green')
