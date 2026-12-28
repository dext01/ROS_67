"""Camera and odometry control from parking exit to the AutoRace finish."""

from itertools import combinations
from math import isfinite, pi, radians

import cv2
import numpy as np


def _arm_stripes(hsv, white, pivot, *, restrict=False):
    """Match coloured stripes with a white stripe between them on the same axis."""
    height, width = white.shape
    red = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170))
           & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 85)).astype(np.uint8)
    red[int(0.82 * height):] = 0
    if restrict:
        # Keep the boom corridor and the region above its right hinge.
        red[:, :int(.15*width)] = 0
        red[:, int(.88*width):] = 0
        red[:int(.30*height), :int(.45*width)] = 0
        if pivot is None:
            red[:int(.30*height)] = 0
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 2 <= w <= 0.10 * width and 2 <= h <= 0.12 * height:
            points.append((x + w // 2, y + h // 2))
    if len(points) > 40:
        return None, False
    # The upright metal arm is dimmer than the painted road markings.
    neutral = (hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 85)
    closed = None
    longest = 0
    raised = False
    for a, b in combinations(points, 2):
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        mid_x, mid_y = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
        # The midpoint can also be red when more than two stripes are visible.
        between = np.linspace(a, b, 13).astype(int)[2:-2]
        ys, xs = between[:, 1], between[:, 0]
        if (dx > max(0.07 * width, longest) and dy < dx * 0.27
                and 0.28 < mid_x / width < 0.72 and mid_y > 0.24 * height
                and white[ys, xs].mean() >= 0.22):
            right = max(a, b)
            # The hinge on the published track is on the car's right.
            closed = (right[0] / width, right[1] / height)
            longest = dx
        if (pivot is not None and dy >= 0.06 * height and dx < 0.25 * dy
                and neutral[ys, xs].mean() >= 0.50):
            lower = max((a, b), key=lambda pt: pt[1])
            if (abs(lower[0] / width - pivot[0]) < 0.09
                    and abs(lower[1] / height - pivot[1]) < 0.10):
                raised = True
    return closed, raised


def _bar_across_lane(hsv):
    """A dark crossbar beside a striped flag vetoes passage, never grants it."""
    h, w = hsv.shape[:2]
    red = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 167)) & (hsv[:, :, 1] > 88) & (hsv[:, :, 2] > 98)
    dark = (hsv[:, :, 2] < 96).astype(np.uint8)
    # Require a broad dark band lighter above AND below, not just dark asphalt.
    lo, hi = int(.32*h), int(.76*h)
    left, right = int(.39*w), int(.61*w)
    stripe = dark[:, left:right].mean(axis=1)
    # At short range only the right half of the arm may remain in view.
    near = dark[:, w//2:int(.86*w)].mean(axis=1)
    gap = max(3, int(.065*h))
    for y in range(lo, hi):
        if (near[y] > .90 and min(near[y-gap], near[y+gap]) < .55
                and red[y-2*gap:y+gap, int(.28*w):int(.53*w)].sum() > .003*w*h):
            return True
        if (stripe[y] > .82 and stripe[y-gap] < .55 and stripe[y+gap] < .55
                and red[y-gap:y+gap, int(.20*w):int(.8*w)].sum() > .00035*w*h):
            return True
    return False


def _stop_line(white, near_y):
    """A continuous white bar crossing the optical axis near the car."""
    height, width = white.shape
    near = white[int(height * near_y):, int(0.30 * width):int(0.70 * width)]
    # Follow the continuous white run through the centre, including slight tilt.
    length = max(4, round(width * 0.12))
    lines = cv2.HoughLinesP(near, 1, np.pi / 180, max(4, length // 2),
                            minLineLength=length, maxLineGap=max(1, width // 160))
    if lines is None:
        return False
    centre = near.shape[1] / 2
    return any(min(x0, x1) < centre < max(x0, x1) and abs(y1 - y0) < abs(x1 - x0) * 0.20
               for x0, y0, x1, y1 in lines[:, 0])


def _finish_checks(white, near_y):
    """Detect two staggered rows of the painted finish checkerboard."""
    height, width = white.shape
    for y in range(int(height * near_y), int(height * 0.97), max(1, height // 200)):
        edges = np.flatnonzero(np.diff(np.r_[False, white[y].astype(bool), False]))
        for i in range(0, len(edges) - 5, 2):
            bounds = edges[i:i + 6]
            widths = np.diff(bounds)
            if (widths.min() < 0.008 * width or widths.max() > 0.15 * width
                    or widths.max() > 2.3 * widths.min()
                    or not bounds[0] < 0.5 * width < bounds[-1]):
                continue
            centres = (bounds[1:] + bounds[:-1]) // 2
            # At the adjoining row the white squares and dark gaps swap places.
            radius = min(round(widths.max()), max(2, height // 10))
            for other in range(max(0, y - radius), min(height, y + radius + 1), 2):
                if np.array_equal(white[other, centres], [0, 1, 0, 1, 0]):
                    return True
    return False


class EndSection:
    def __init__(self, *, stop_line_y=0.63, finish_y=0.56,
                 finish_min_m=0.85, finish_roll_m=0.48, gate_bar_check=False):
        """Row thresholds are frame fractions. Distances are wheel odometry metres."""
        if not (0 < stop_line_y < 0.95 and 0 < finish_y < 0.95
                and isfinite(finish_min_m) and finish_min_m > 0
                and isfinite(finish_roll_m) and finish_roll_m > 0):
            raise ValueError('Invalid gate/finish calibration')
        self.gate_bar_check = gate_bar_check
        self.stop_line_y = stop_line_y
        self.finish_y = finish_y
        self.finish_min_m = finish_min_m
        self.finish_roll_m = finish_roll_m
        self.stage = 'GATE_APPROACH'
        self.pivot = None
        self.closed_while_stopped = False
        self.open_samples = 0
        self.finish_samples = 0
        self.gate_path = None
        self.last_yaw = None
        self.turn_rad = 0.0
        self.stop_path = None
        self.still_since = None
        self.last_time = None

    def step(self, frame, path_m, speed_mps, now_s, lane_cmd, *, yaw_rad=None):
        """Call once per fresh BGR frame with the latest measured pose and speed."""
        stop = (self.stage, 0.0, 0.0, self.stage == 'FINISHED')
        if self.stage == 'FINISHED':
            return stop
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or min(frame.shape[:2]) < 16 or frame.dtype != np.uint8
                or not all(isfinite(x) for x in (path_m, speed_mps, now_s))
                or (yaw_rad is not None and not isfinite(yaw_rad))):
            self.open_samples = self.finish_samples = 0
            self.still_since = None
            return stop
        if self.last_time is not None and not 0 < now_s - self.last_time <= 0.4:
            self.open_samples = self.finish_samples = 0
            self.still_since = None
            if now_s <= self.last_time:
                return stop
        self.last_time = now_s
        if yaw_rad is not None and self.gate_path is not None:
            if self.last_yaw is not None:
                self.turn_rad += (yaw_rad - self.last_yaw + pi) % (2 * pi) - pi
            self.last_yaw = yaw_rad
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 160)).astype(np.uint8)
        if self.stage in ('GATE_APPROACH', 'GATE_WAIT', 'GATE_PASS'):
            closed, raised = _arm_stripes(hsv, white, self.pivot, restrict=self.gate_bar_check)
            if self.gate_bar_check and _bar_across_lane(hsv):
                self.stage = 'GATE_WAIT'
                self.open_samples = 0
                if closed and abs(speed_mps) <= .015:
                    self.pivot = closed
                    self.closed_while_stopped = True
                return self.stage, 0., 0., False
            if self.stage == 'GATE_APPROACH':
                # If the arm dominates the view, stop even with a worn stop line.
                if _stop_line(white, self.stop_line_y) or (closed and closed[1] > 0.70):
                    self.stage = 'GATE_WAIT'
            if self.stage == 'GATE_PASS':
                if closed:
                    self.stage = 'GATE_WAIT'
                    self.closed_while_stopped = False
                    self.open_samples = 0
                elif path_m - self.gate_path >= 0.85:
                    self.stage = 'FINISH_APPROACH'
            if self.stage == 'GATE_WAIT':
                if closed and abs(speed_mps) <= 0.015:
                    self.pivot = closed
                    self.closed_while_stopped = True
                if (self.closed_while_stopped and raised and not closed
                        and lane_cmd is not None and abs(speed_mps) <= 0.015):
                    self.open_samples += 1
                else:
                    self.open_samples = 0
                if self.open_samples >= 3:
                    self.gate_path = path_m
                    self.last_yaw = yaw_rad
                    self.turn_rad = 0.0
                    self.stage = 'GATE_PASS'
                else:
                    return self.stage, 0.0, 0.0, False

        if (self.stage == 'FINISH_APPROACH' and lane_cmd is not None
                and path_m - self.gate_path >= self.finish_min_m
                and (self.last_yaw is None or abs(self.turn_rad) >= radians(125))):
            if _finish_checks(white, self.finish_y):
                self.finish_samples += 1
                if self.finish_samples == 1:
                    self.stop_path = path_m + self.finish_roll_m
                if self.finish_samples >= 2:
                    self.stage = 'FINISH_CROSS'
            else:
                self.finish_samples = 0
        if self.stage == 'FINISH_CROSS' and path_m >= self.stop_path:
            self.stage = 'FINISH_STOP'
        if self.stage == 'FINISH_STOP':
            if abs(speed_mps) > 0.015:
                self.still_since = None
            elif self.still_since is None:
                self.still_since = now_s
            elif now_s - self.still_since >= 0.25:
                self.stage = 'FINISHED'
            return self.stage, 0.0, 0.0, self.stage == 'FINISHED'
        if lane_cmd is None or not all(isfinite(x) for x in lane_cmd):
            self.finish_samples = 0
            return self.stage, 0.0, 0.0, False
        cap = 0.08 if self.stage == 'FINISH_CROSS' else 0.12
        return self.stage, min(max(0.0, lane_cmd[0]), cap), lane_cmd[1], False
