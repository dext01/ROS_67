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
                                    {'sprint_mps': 1.0}, {'brake_lead_m': 0.25}])
def test_config(kwargs):
    with pytest.raises(ValueError):
        StartSection(**kwargs)
