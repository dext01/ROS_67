from math import cos, isfinite, pi

import cv2
import numpy as np


def tape_x(mask):
    """Median of stripe midpoints on scanlines with one plausible tape segment."""
    points = []
    width = mask.shape[1]
    for row in mask[::3]:
        edges = np.flatnonzero(np.diff(np.r_[False, row != 0, False]))
        stripes = [(a + b - 1) / 2 for a, b in zip(edges[::2], edges[1::2])
                   if max(2, 0.004 * width) <= b - a <= 0.13 * width]
        if len(stripes) == 1:
            points.append(stripes[0])
    if len(points) >= max(2, mask[::3].shape[0] // 2):
        return float(np.median(points))
    return None


def lane_error(bgr, yellow, white, lane_width):
    """Positive error means the lane centre is left of the optical axis."""
    height, width = bgr.shape[:2]
    band = bgr[int(0.68 * height):int(0.82 * height)]
    if not band.size:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    left = tape_x(cv2.inRange(hsv, *yellow))
    right = tape_x(cv2.inRange(hsv, *white))
    if left is not None and right is not None:
        if not 0.15 * width < right - left < 0.98 * width:
            return None
        centre = (left + right) / 2
    elif left is not None:
        centre = left + lane_width * width / 2
    elif right is not None:
        centre = right - lane_width * width / 2
    else:
        return None
    return float(np.clip(1 - 2 * centre / width, -1, 1))


def scan_fault(ranges, angle_min, increment, range_min, range_max):
    """Angles follow ROS conventions with forward at zero in the scan frame."""
    if not (all(map(isfinite, (angle_min, increment, range_min, range_max)))
            and increment != 0 and 0 <= range_min < 0.35 <= range_max):
        return 'scan_invalid'
    count = 0
    valid = 0
    for i, distance in enumerate(ranges):
        if cos(angle_min + i * increment) < cos(pi / 6):
            continue
        count += 1
        if distance == float('inf') or range_min <= distance <= range_max:
            valid += 1
            if distance < 0.35:
                return 'obstacle'
        elif 0 < distance < range_min or distance == -float('inf'):
            return 'scan_invalid'
    if count < 0.85 * (pi / 3) / abs(increment) or not valid or valid < 0.9 * count:
        return 'scan_invalid'
    return None


def velocity(error, derivative, kp, kd, speed, max_turn):
    turn = float(np.clip(kp * error + kd * derivative, -max_turn, max_turn))
    return speed * (1 - 0.5 * abs(turn) / max_turn), turn
