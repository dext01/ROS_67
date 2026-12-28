from math import atan2, cos, isfinite, pi, sin, tan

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


def paired_tape_error(bgr, yellow, white, single_tape_fallback=False, *, horizon=249.2):
    """Robocar 10: fit paired tape centres above the start checkerboard."""
    height, width = bgr.shape[:2]
    # Horizon is the row of vanishing lane width at 480p. A tilt moves
    # both the search band and its expected cross-section together.
    if not isfinite(horizon) or not 140 <= horizon <= 320:
        return None
    top, bottom = [round(height * (horizon + d) / 480) for d in (29.2, 72.4)]
    if bottom <= top:
        return None
    hsv = cv2.cvtColor(bgr[top:bottom], cv2.COLOR_BGR2HSV)
    masks = [cv2.inRange(hsv, *bounds) for bounds in (yellow, white)]

    def stripes(row):
        edges = np.flatnonzero(np.diff(np.r_[False, row != 0, False])).reshape(-1, 2)
        return [(a + b - 1) / 2 for a, b in edges if .009 * width <= b - a <= .055 * width]

    centres = []
    samples = []
    single_left = []
    single_right = []
    for y in range(0, bottom - top, 3):
        # Measured separation of tape centres: 306 px at y=290, 531 at y=320.
        expected = (7.5 * ((y + top) * 480 / height - horizon)) * width / 640
        left, right = (stripes(mask[y]) for mask in masks)
        samples.append((y, expected, left, right))
        pairs = [(l + r) / 2 for l in left for r in right if abs(r - l - expected) < .09 * expected]
        if len(pairs) == 1:
            centres.append(pairs[0])
        elif single_tape_fallback:
            if len(left) == 1 and not right:
                single_left.append(left[0] + expected / 2)
            elif len(right) == 1 and not left:
                single_right.append(right[0] - expected / 2)
    if len(centres) >= 6:
        centre = np.median(centres)
        if np.median(np.abs(np.asarray(centres) - centre)) > width * .025:
            return None
        return float(np.clip(1 - 2 * centre / width, -1.0, 1.0))
    # Allow modest pitch changes only with two converging, consistent edges.
    pairs = []
    for y, expected, left, right in samples:
        candidates = [(l, r) for l in left for r in right
                      if .78 * expected < r - l < 1.22 * expected]
        if len(candidates) == 1:
            pairs.append((y, *candidates[0]))
    if len(pairs) >= 8:
        rows, left, right = np.array(pairs).T
        split = len(rows) // 2
        span = np.median(rows[split:]) - np.median(rows[:split])
        separation = right - left
        growth = np.median(separation[split:]) - np.median(separation[:split])
        mid = (left + right) / 2
        if (4 < growth / span * height / width * 640 / 480 < 11
                and np.median(abs(mid - np.median(mid))) < width * .025):
            return float(np.clip(1 - 2 * np.median(mid) / width, -1., 1.))
    if single_tape_fallback:
        # Guard against wide glare/flooding on the opposite colour mask.
        y_occ = float(np.mean(masks[0] != 0))
        w_occ = float(np.mean(masks[1] != 0))
        chosen = None
        if len(single_left) >= 6 and w_occ < 0.20:
            chosen = single_left
        elif len(single_right) >= 6 and w_occ < 0.20:
            chosen = single_right
        if chosen is not None:
            centre = np.median(chosen)
            if np.median(np.abs(np.asarray(chosen) - centre)) <= width * .03:
                return float(np.clip(1 - 2 * centre / width, -1.0, 1.0))
        # The adjacent return lane can create a second white stripe.
        # Keep only a widening right edge with a continuous dark inner margin.
        track = []
        for y, _, _, right in samples:
            candidates = []
            for x in right:
                if not .54*width < x < .97*width:
                    continue
                inner = hsv[y, int(x-.10*width):int(x-.035*width), 2]
                if inner.size and np.mean(inner < 155) > .85:
                    candidates.append(x)
            if len(candidates) == 1:
                track.append((y, candidates[0]))
        if len(track) >= 10 and w_occ < .20:
            ys, xs = np.asarray(track).T
            slope, intercept = np.polyfit(ys, xs, 1)
            residual = abs(xs - slope*ys - intercept)
            estimate = xs - 3.75*((ys+top)*480/height - horizon)*width/640
            if (2.35 < slope*height/width*640/480 < 5.3
                    and np.max(residual) < width*.009
                    and (not centres or abs(np.median(estimate)-np.median(centres)) < .05*width)
                    and np.ptp(estimate) < width*.065
                    and .24*width < np.median(estimate) < .76*width):
                return float(1 - 2*np.median(estimate)/width)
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


def construction_obstacle(points, linear, angular):
    """Check lidar returns against the robocar footprint before and during a slow turn."""
    if abs(linear) > 0.14 or abs(angular) > 0.90:
        return True
    x, y = points.T
    for t in (0.0, 0.10, 0.20, 0.30):
        yaw = angular * t
        if abs(angular) < 1e-4:
            tx, ty = linear * t, 0.0
        else:
            tx = linear * sin(yaw) / angular
            ty = linear * (1 - cos(yaw)) / angular
        ahead = cos(yaw) * (x - tx) + sin(yaw) * (y - ty)
        side = -sin(yaw) * (x - tx) + cos(yaw) * (y - ty)
        # Pad the chassis and the wider strip across the two driven wheels.
        body = (ahead >= -0.226) & (ahead <= 0.085) & (abs(side) < 0.097)
        wheels = (abs(ahead) < 0.060) & (abs(side) < 0.124)
        if np.any(body | wheels):
            return True
    return False


def velocity(error, derivative, kp, kd, speed, max_turn):
    turn = float(np.clip(kp * error + kd * derivative, -max_turn, max_turn))
    return speed * (1 - 0.5 * abs(turn) / max_turn), turn


class GroundLane:
    """Follow the lane on the ground plane using calibrated camera extrinsics."""

    def __init__(self, pitch, camera_x, camera_y=-0.00567, hfov=115 * pi / 180):
        self.pitch = pitch
        self.camera_x = camera_x
        self.camera_y = camera_y
        self.hfov = hfov
        self.forward = np.linspace(0.29, 0.60, 17)
        self.lateral = np.linspace(0.78, -0.78, 313)
        self.maps = None
        self.projection = None

    def _maps(self, shape, pitch):
        height, width = shape
        f = width / (2 * tan(self.hfov / 2))
        along = self.forward[:, None] - self.camera_x
        depth = cos(pitch) * along + sin(pitch) * 0.103
        down = cos(pitch) * 0.103 - sin(pitch) * along
        u = width / 2 - f * (self.lateral[None, :] - self.camera_y) / depth
        v = height / 2 + f * down / depth
        return u.astype(np.float32), np.broadcast_to(v, u.shape).astype(np.float32)

    def _tapes(self, row):
        transitions = np.flatnonzero(np.diff(np.r_[False, row != 0, False]))
        return [float((self.lateral[lo] + self.lateral[hi - 1]) / 2)
                for lo, hi in zip(transitions[::2], transitions[1::2])
                if 2 <= hi - lo <= 22 and lo > 0 and hi < len(row)]

    def error(self, frame, yellow, white, body_pitch=0.0):
        projection = (frame.shape[:2], round(self.pitch + body_pitch, 2))
        if projection != self.projection:
            self.projection = projection
            self.maps = self._maps(*projection)
        ground = cv2.remap(frame, *self.maps, cv2.INTER_NEAREST)
        hsv = cv2.cvtColor(ground, cv2.COLOR_BGR2HSV)
        ys, ws = cv2.inRange(hsv, *yellow), cv2.inRange(hsv, *white)
        hits = [(self._tapes(y), self._tapes(w)) for y, w in zip(ys, ws)]
        pairs = []
        for i, (left, right) in enumerate(hits):
            candidates = [(a, b) for a in left for b in right if 0.30 <= a - b <= 0.82]
            if candidates:
                a, b = min(candidates, key=lambda p: abs(sum(p) / 2) + 0.35 * abs(p[0] - p[1] - 0.55))
                pairs.append((i, (a + b) / 2))
        if len(pairs) >= 3:
            near = pairs[:9]
        else:
            near = [(i, left[0] - 0.30 if left else right[0] + 0.30)
                    for i, (left, right) in enumerate(hits) if len(left) + len(right) == 1]
            near = near[:9]
        if len(near) < 2:
            return None
        heading = np.median([atan2(y, self.forward[i]) for i, y in near])
        return float(np.clip(heading, -1.0, 1.0))


def box_sweep_blocked(points, linear, angular, margin=.005, steps=12):
    """Drive axle frame. Full 231 mm rear overhang, including the side away from the turn."""
    if not np.isfinite((linear, angular)).all() or not len(points):
        return True
    # Only for low-speed construction, never replace the independent front guard.
    x, y = points.T
    near = (x > -.36) & (x < .23) & (np.abs(y) < .26)
    if not near.any():
        return False
    x, y = x[near], y[near]
    t = np.arange(steps+1)[:, None] * .05
    a = angular*t
    c, s = np.cos(a), np.sin(a)
    dx = linear*t if abs(angular) < 1e-5 else linear*s/angular
    dy = 0. if abs(angular) < 1e-5 else linear*(1.-c)/angular
    along = c*(x-dx) + s*(y-dy)
    side = -s*(x-dx) + c*(y-dy)
    return bool(np.any((along >= -.231-margin) & (along <= .048+margin)
                       & (np.abs(side) <= .11025+margin)))


def slalom_scan_fault(scan, yaw, laser_x, linear, angular):
    """Keep 35 cm forward range, filtering only lateral points outside the swept corridor."""
    start = scan.angle_min + yaw
    args = (scan.ranges, start, scan.angle_increment, scan.range_min, scan.range_max)
    reason = scan_fault(*args)
    if (reason != 'obstacle' or not 0 < linear <= .09 or not abs(angular) <= .36
            or abs(yaw-pi) > .001 or laser_x != -.13):
        return reason
    # Revalidate the full sector. scan_fault may return on the first obstacle.
    ranges = np.asarray(scan.ranges, dtype=float)
    angles = start + np.arange(len(ranges)) * scan.angle_increment
    front = np.cos(angles) >= cos(pi/6)
    if np.any(front & (~(ranges >= scan.range_min) |
                       ((ranges > scan.range_max) & np.isfinite(ranges)))):
        return 'scan_invalid'
    valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    if scan_fault(np.maximum(ranges, .35), *args[1:]) is not None:
        return 'scan_invalid'
    x = laser_x + ranges[valid]*np.cos(angles[valid])
    y = ranges[valid]*np.sin(angles[valid])
    # Drive axle coordinates; measured half width 110.25 mm plus 25 mm.
    # Pad the entire rectangle, including the rear overhang. Project both
    # the chassis and the forward safety corridor through 0.6 s of turning.
    for t in (0., .1, .2, .3, .4, .5, .6):
        a = angular*t
        dx = linear*t if abs(angular)<1e-5 else linear*sin(a)/angular
        dy = 0. if abs(angular)<1e-5 else linear*(1-cos(a))/angular
        u = cos(a)*(x-dx)+sin(a)*(y-dy)
        v = -sin(a)*(x-dx)+cos(a)*(y-dy)
        if np.any((u >= -.238) & (u <= .22) & (np.abs(v) <= .136)):
            return 'obstacle'
    return None
