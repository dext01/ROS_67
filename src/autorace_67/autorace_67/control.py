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
    top, bottom = int(0.43 * height), int(0.87 * height)
    if bottom <= top or not width:
        return None
    hsv = cv2.cvtColor(bgr[top:bottom], cv2.COLOR_BGR2HSV)
    left_mask, right_mask = cv2.inRange(hsv, *yellow), cv2.inRange(hsv, *white)
    samples = []
    # The far band sees a bend earlier. Near-only observations remain usable
    # when a bump tilts the camera or a transverse marking hides one band.
    single = []
    bands = [(0.43, 0.48, 0.20), (0.48, 0.54, 0.40), (0.54, 0.60, 0.40),
             (0.60, 0.68, 0.30), (0.68, 0.82, 0.50), (0.82, 0.87, 0.20)]
    for y0, y1, weight in bands:
        rows = slice(int(y0 * height) - top, int(y1 * height) - top)
        left, right = tape_x(left_mask[rows]), tape_x(right_mask[rows])
        if left is not None and right is not None and 0.15 * width < right - left < 0.98 * width:
            samples.append(((left + right) / 2, weight))
        elif left is not None and right is None:
            single.append((left + lane_width * width / 2, weight))
        elif right is not None and left is None:
            single.append((right - lane_width * width / 2, weight))
    samples = samples or single
    if not samples:
        return None
    centre = sum(x * w for x, w in samples) / sum(w for _, w in samples)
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
