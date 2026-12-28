from math import atan2, cos, hypot, pi, sin, tan

import cv2
import numpy as np
import pytest

from autorace_67.control import scan_fault
from autorace_67.middle import MiddleSection, local, parking_axis, parking_cells, world, wrap


HFOV = np.deg2rad(115)
INC = pi / 360
ANGLES = np.arange(720) * INC - pi
F = 320 / tan(HFOV / 2)


def environment(pose, boxes=(), cells=(), marker=None):
    """Render a level pinhole camera and a planar scan independently of the controller."""
    frame = np.zeros((480, 640, 3), np.uint8)
    ranges = np.full(720, np.inf)
    for cx, cy in cells:
        corners = [(cx+dx, cy+dy) for dx, dy in
                   [(-.26, -.34), (.26, -.34), (.26, .34), (-.26, .34)]]
        points = [local(pose, p) for p in corners]
        if all(x > .12 for x, _ in points):
            pix = np.array([(320-F*y/x, 240+F*.103/x) for x, y in points], np.int32)
            cv2.fillConvexPoly(frame, pix, (255, 110, 30))

    for point in list(boxes) + ([marker] if marker is not None else []):
        x, y = local(pose, point)
        angle, distance = atan2(y, x), hypot(x, y)
        if distance == 0:
            continue
        rays = np.abs((ANGLES-angle + pi) % (2*pi) - pi) < atan2(.055, distance)
        ranges[rays] = np.minimum(ranges[rays], distance)
        if point in boxes and x > .20:
            u = 320 - F*y/x
            cv2.rectangle(frame, (int(u-F*.05/x), int(240-F*.097/x)),
                          (int(u+F*.05/x), int(240+F*.103/x)), (0, 100, 255), -1)
    return frame, ranges


def advance(pose, v, w):
    return (pose[0] + v*.08*cos(pose[2]), pose[1] + v*.08*sin(pose[2]),
            wrap(pose[2] + .08*w))


@pytest.mark.parametrize('first', [1, -1])
def test_three_observed_blocks_in_both_layouts(first):
    scene = [(0.8, .18*first), (1.55, -.18*first), (2.3, .18*first)]
    section = MiddleSection()
    pose = (0., 0., 0.)
    min_gaps = [10.] * 3
    for i in range(1600):
        img, scan = environment(pose, boxes=scene)
        state, v, w, _ = section.step(img, scan, -pi, INC, pose, 0., i*.08, (.12, 0.))
        if state == 'parking_search':
            break
        for j, (x, y) in enumerate(scene):
            if abs(pose[0]-x) < .13:
                min_gaps[j] = min(min_gaps[j], abs(pose[1]-y))
        # Verify compatibility with the actual watchdog.
        assert not np.any(scan[np.abs(ANGLES) <= pi/6] < .35)
        pose = advance(pose, v, w)
    assert section.blocks == 3, (state, pose, section.__dict__)
    assert all(.21 < gap < 1. for gap in min_gaps)



@pytest.mark.parametrize('first', [1, -1])
def test_close_blocks_with_odometry_offset_and_front_watchdog(first):
    road = (5.0, 2.0, 0.18)
    boxes = [world(road, x, first * side * 0.188)
             for x, side in [(0.0, 1), (0.49, -1), (0.98, 1)]]
    controller = MiddleSection(scan_x=-0.13, construction_slots=(-1.23, -0.74, -0.25))
    controller.road = (4.4, 1.6, 0.06)
    pose = (*world(road, -0.8, 0.0), road[2])
    for i in range(800):
        image, _ = environment(pose, boxes=boxes)
        image[image[:, :, 2] == 255] = 225
        lidar_pose = (*world(pose, -0.13, 0.0), pose[2])
        _, ranges = environment(lidar_pose, boxes=boxes)
        stage, v, w, _ = controller.step(image, ranges, -pi, INC, pose, 0.0,
                                         i * 0.08, (0.12, 0.0))
        assert scan_fault(ranges, -pi, INC, 0.05, 12.0) is None, (stage, pose)
        if stage == 'parking_search':
            break
        pose = advance(pose, v, w)
    assert controller.blocks == 3, (stage, pose)


CELLS = [(1.0, .66), (1.54, .66)]


@pytest.mark.parametrize('occupied', [0, 1])
def test_enters_free_bay_nose_first_holds_and_returns(occupied):
    section = MiddleSection()
    section.stage = 'parking_search'
    pose = (0., 0., 0.)
    last_v = 0.
    holds = []
    backed_out = False
    for i in range(1800):
        img, scan = environment(pose, cells=CELLS, marker=CELLS[occupied])
        stage, v, w, done = section.step(img, scan, -pi, INC, pose, last_v, i*.08,
                                         (.10, 0.))
        if stage == 'parking_hold':
            assert hypot(*local(pose, CELLS[1-occupied])) < .1
            assert abs(wrap(pose[2]-pi/2)) < .16
            assert v == w == 0.
            holds.append(i*.08)
        if v < 0:
            backed_out = True
        pose = advance(pose, v, w)
        last_v = v
        if done:
            break
    assert stage == 'middle_done', (stage, pose, section.__dict__)
    assert abs(pose[1]) < .06 and abs(pose[2]) < .08
    assert holds[-1] - holds[0] >= 2.5 and backed_out


def test_bay_choice_needs_positive_marker_and_clear_other_cell():
    pose = (0., 0., 0.)
    img, ranges = environment(pose, cells=CELLS)
    assert len(parking_cells(img, HFOV, 0., 0.)) == 2
    section = MiddleSection()
    section.stage = 'parking_search'
    for k in range(8):
        stage, v, w, _ = section.step(img, ranges, -pi, INC, pose, 0., k*.08, (.1, 0.))
        assert (stage, v, w) == ('parking_search', 0., 0.)


def test_reverse_waits_for_clear_rear_scan():
    section = MiddleSection()
    section.stage = 'parking_reverse'
    section.mouth = (0., 0.)
    pose = (0., .6, pi/2)
    img, scan = environment(pose)
    scan[:3] = 0.18
    assert section.step(img, scan, -pi, INC, pose, 0., .1, None)[1:3] == (0., 0.)
    scan[:3] = np.inf
    assert section.step(img, scan, -pi, INC, pose, 0., .2, None)[1] < 0.


def test_clipped_far_bay_recovers_both_centres_for_lidar_confirmation():
    far_bay = (0.92, 0.80)
    frame, _ = environment((0.0, 0.0, 0.0), cells=[far_bay])
    assert np.any(frame[:, 0])
    centres = parking_cells(frame, HFOV, 0.0, 0.0, allow_clipped_pair=True)
    assert len(centres) == 2
    assert centres[1] == pytest.approx(far_bay, abs=0.06)
    assert centres[0] == pytest.approx((0.38, 0.80), abs=0.06)


@pytest.mark.parametrize('offset', [-0.12, 0.12])
def test_parking_axis_recovers_centre_and_heading_with_one_visible_border(offset):
    frame = np.zeros((480, 640, 3), np.uint8)
    yaw = 0.14
    pitch = 0.20
    xy = []
    for x, y in [(0.01, -0.265), (0.50, -0.265), (0.50, 0.265), (0.01, 0.265)]:
        ahead = x * cos(yaw) - y * sin(yaw) - 0.065
        side = offset + x * sin(yaw) + y * cos(yaw) + 0.00567
        depth = cos(pitch) * ahead + sin(pitch) * 0.103
        assert depth != 0
        # The nearest edge is behind the camera. Clip it at the image bottom.
        if depth <= 0.008:
            ahead = 0.015
            depth = cos(pitch) * ahead + sin(pitch) * 0.103
        vertical = cos(pitch) * 0.103 - sin(pitch) * ahead
        xy.append((round(320 - F * side / depth), round(240 + F * vertical / depth)))
    cv2.fillConvexPoly(frame, np.asarray(xy, np.int32), (100, 67, 25))
    result = parking_axis(frame, HFOV, pitch, 0.065)
    assert result == pytest.approx((offset, yaw), abs=0.07)


def test_dashed_bay_needs_confirmation_and_occupied_marker():
    from autorace_67.middle import parking_mouth
    frame = np.full((480, 640, 3), 55, np.uint8)
    frame[220:268, :25] = (185, 92, 42)
    for x, y, w, h in [(89, 242, 32, 6), (142, 230, 45, 6), (175, 224, 12, 3)]:
        frame[y:y+h, x:x+w] = 220
    assert parking_mouth(frame, HFOV, .20, .065) == []
    frame[220:268, :141] = (185, 92, 42)
    frame[242:248, 89:121] = 220
    section = MiddleSection(camera_pitch_deg=11.459, camera_x=.065, parking_dividers=True)
    pose = (0., 0., 0.)
    section.observe_cells(frame, pose)
    assert not section.cells
    section.observe_cells(frame, pose)
    assert len(section.cells) == 2
    section.stage = 'parking_search'
    assert section.step(frame, np.full(720, np.inf), -pi, INC, pose, 0., .1, (.1, 0.))[1:3] == (0., 0.)
