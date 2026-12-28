"""Construction and nose-in parking on the straight sections of the course."""
from math import atan, atan2, cos, hypot, isfinite, pi, sin, tan

import cv2
import numpy as np


def wrap(angle):
    return atan2(sin(angle), cos(angle))


def local(pose, point):
    dx, dy = point[0] - pose[0], point[1] - pose[1]
    return (cos(pose[2]) * dx + sin(pose[2]) * dy,
            -sin(pose[2]) * dx + cos(pose[2]) * dy)


def world(pose, x, y):
    return (pose[0] + cos(pose[2]) * x - sin(pose[2]) * y,
            pose[1] + sin(pose[2]) * x + cos(pose[2]) * y)


def steer(pose, target, reverse=False):
    x, y = local(pose, target)
    angle = atan2(-y, -x) if reverse else atan2(y, x)
    speed = min(0.13, max(0.04, hypot(x, y) * 0.65))
    if abs(angle) > 0.45:
        speed = 0.0
    return -speed if reverse else speed, float(np.clip(2 * angle, -0.85, 0.85))


def turn(pose, heading):
    error = wrap(heading - pose[2])
    return 0.0, float(np.clip(2 * error, -0.8, 0.8))


class Scan:
    def __init__(self, ranges, angle_min, increment, offset_x=0.0):
        self.offset_x = offset_x
        self.r = np.asarray(ranges, dtype=float)
        self.a = angle_min + np.arange(self.r.size) * increment
        self.xy = np.full((self.r.size, 2), np.nan)
        valid = np.isfinite(self.r) & (self.r > 0.04)
        self.xy[valid, 0] = offset_x + self.r[valid] * np.cos(self.a[valid])
        self.xy[valid, 1] = self.r[valid] * np.sin(self.a[valid])

    def sector(self, bearing, half_width):
        return np.abs((self.a - bearing + pi) % (2 * pi) - pi) <= half_width

    def clear(self, bearing, half_width, distance):
        rays = self.r[self.sector(bearing, half_width)]
        return rays.size >= 3 and bool(np.all(rays > distance))


def construction_road(scan, pose, nominal_yaw, spacing):
    """Locate the straight from consecutive blocks using only lidar and odometry."""
    points = scan.xy
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    clusters = np.split(points, np.flatnonzero(~np.isfinite(gaps) | (gaps > 0.065)) + 1)
    reference = (*pose[:2], nominal_yaw)
    centres = []
    for group in clusters:
        if len(group) < 3 or np.ptp(group, axis=0).max() > 0.25:
            continue
        centre = world(pose, *np.median(group, axis=0))
        x, y = local(reference, centre)
        if 0.22 < x < 2.45 and abs(y) < 0.80:
            centres.append((x, y))
    centres.sort()

    candidates = []
    for i, (ax, ay) in enumerate(centres):
        if ax > 1.25:
            break
        for bx, by in centres[i + 1:]:
            dx, dy = bx - ax, by - ay
            if not (spacing - 0.18 < dx < spacing + 0.18 and 0.22 < abs(dy) < 0.53):
                continue
            expected_side = 0.376 if dy > 0 else -0.376
            offset = wrap(atan2(dy, dx) - atan2(expected_side, spacing))
            if abs(offset) > 0.24 or abs(hypot(dx, dy) - hypot(spacing, expected_side)) > 0.13:
                continue
            # Prefer the nearest pair. Use a visible third block to refine the heading.
            for cx, cy in centres[i + 2:]:
                if abs(cx - ax - 2 * spacing) < 0.16 and abs(cy - ay) < 0.19:
                    offset = atan2(cy - ay, cx - ax)
                    break
            heading = nominal_yaw + offset
            first = world(reference, ax, ay)
            centre = world((*first, heading), 0., expected_side / 2)
            candidates.append((ax + abs(offset) * 0.15, (*centre, heading)))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def block(frame, scan, hfov, camera_x=0.0):
    """Match the nearest upright orange face to a group of lidar returns."""
    h, w = frame.shape[:2]
    f = w / (2 * tan(hfov / 2))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (3, 125, 75), (20, 255, 255))
    # Join the orange patches above/below the black horizontal stripe.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((max(3, h // 45), 3), np.uint8))
    boxes = []
    observed = False
    bearing = np.arctan2(scan.xy[:, 1], scan.xy[:, 0] - camera_x)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, width, height = cv2.boundingRect(contour)
        if height < h * 0.025 or width < 3 or not 0.18 < width / height < 1.65:
            continue
        if y + height < h * 0.25:
            continue
        observed = True
        left = atan((w / 2 - x) / f)
        right = atan((w / 2 - x - width) / f)
        hits = scan.xy[(bearing >= right - 0.02) & (bearing <= left + 0.02)]
        hits = hits[np.isfinite(hits[:, 0]) & (hits[:, 0] > 0.18) & (hits[:, 0] < 1.35)]
        if len(hits) >= 2:
            nearest = np.min(np.linalg.norm(hits, axis=1))
            face = hits[np.linalg.norm(hits, axis=1) < nearest + 0.11]
            if len(face) >= 2:
                boxes.append(np.median(face, axis=0))
    return observed, min(boxes, key=lambda p: p[0]) if boxes else None


def parking_cells(frame, hfov, pitch, camera_x, *, allow_clipped_pair=False):
    """Fit the blue floor outlines in metres on the camera's ground plane."""
    h, w = frame.shape[:2]
    f = w / (2 * tan(hfov / 2))
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                       (90, 95, 65), (133, 255, 255))
    cells = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < w * h * 0.0007:
            continue
        u, v = c[:, 0, :].astype(float).T
        clipped_left = min(u) < 1
        if (clipped_left and not allow_clipped_pair) or max(u) > w - 2 or max(v) > h - 2:
            continue
        down = sin(pitch) + cos(pitch) * (v - h / 2) / f
        if np.any(down < 0.025):
            continue
        scale = 0.103 / down
        points = np.column_stack((camera_x + scale * (cos(pitch) - sin(pitch) * (v-h/2)/f),
                                  scale * (w / 2 - u) / f)).astype(np.float32)
        rect = cv2.minAreaRect(points)
        widths = sorted(rect[1])
        area = cv2.contourArea(points)
        bounds_area = widths[0] * widths[1]
        if 0.43 <= widths[0] <= 0.63 and 0.57 <= widths[1] <= 0.83:
            if area >= 0.62 * bounds_area:
                if clipped_left:
                    corners = cv2.boxPoints(rect)
                    edges = np.roll(corners, -1, axis=0) - corners
                    along = edges[np.argmin(np.linalg.norm(edges, axis=1))]
                    if along[0] < 0:
                        along = -along
                    if along[0] < 0.43 or abs(along[1]) > 0.18 or widths[1] < 0.62:
                        continue
                    along *= 0.54 / np.linalg.norm(along)
                    cells.append(tuple(np.asarray(rect[0]) - along))
                cells.append(rect[0])
        elif (0.59 <= widths[0] <= 0.84 and 0.96 <= widths[1] <= 1.23
              and area >= 0.52 * bounds_area):
            # At a distance the white divider can be thinner than one pixel.
            corners = cv2.boxPoints(rect)
            edges = np.roll(corners, -1, axis=0) - corners
            long_edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
            for sign in (-1, 1):
                cells.append(tuple(np.asarray(rect[0]) + sign * long_edge / 4))
    return cells


def parking_mouth(frame, hfov, pitch, camera_x):
    """Find the centre T on the dashed boundary, with blue pavement to its left."""
    h, w = frame.shape[:2]
    f = w / (2 * tan(hfov / 2))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    y0 = max(0, int(h/2 - f*tan(pitch) + .02*h))
    crop = hsv[y0:int(.8*h), :int(.48*w)]
    if not crop.size:
        return []
    bright = cv2.inRange(crop, (0, 0, 168), (179, 80, 255))
    marks = []
    for x, y, width, height, area in cv2.connectedComponentsWithStats(bright)[2][1:]:
        if not (.013*w < width < .20*w and 1 <= height < .055*h
                and width >= 2*height and area >= 8):
            continue
        marks.append((x, y, width, height))
    # The divider extends rightward from the dashed edge into the lane.
    # Require paint on both sides of the joint and one unambiguous candidate.
    if not 3 <= len(marks) <= 24:
        return []
    candidates = []
    for x, y, width, height in marks:
        if width < .055*w or x < .055*w:
            continue
        u, v = x + .22*width, y + .5*height
        before = [(a+b/2, c+d/2) for a,c,b,d in marks
                  if a+b < x and c > v and b <= .86*width]
        after = [(a+b/2, c+d/2) for a,c,b,d in marks
                 if a > u and c+d < y and b <= .75*width]
        if not any(abs(v - (yc+(u-xc)*(yd-yc)/(xd-xc))) < .012*h
                   for xc,yc in before for xd,yd in after):
            continue
        patch = crop[y:y+int(.025*h), max(0,x-int(.12*w)):x]
        blue = cv2.inRange(patch, (90, 75, 55), (135, 255, 255))
        if cv2.countNonZero(blue) < .35*blue.size:
            continue
        r = (v+y0-h/2)/f
        down = sin(pitch) + cos(pitch)*r
        if down <= .035:
            continue
        depth = .103/down
        forward = camera_x + depth*(cos(pitch)-sin(pitch)*r)
        lateral = depth*(w/2-u)/f
        if .46 < forward < 1.55 and .18 < lateral < .62:
            candidates.append((forward, lateral))
    if len(candidates) != 1:
        return []
    x, y = candidates[0]
    return [(x-.27, y+.34), (x+.27, y+.34)]


def divider_cells(frame, hfov, pitch, camera_x):
    """Project three white bay boundaries into metres on the left of the lane."""
    h, w = frame.shape[:2]
    f = w / (2 * tan(hfov / 2))
    white = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                        (0, 0, 165), (179, 65, 255))
    # Exclude walls above the horizon and long lane tapes parallel to travel.
    white[:max(0, int(h/2 - f*tan(pitch)))] = 0
    lines = cv2.HoughLinesP(white, 1, np.pi/360, max(9, w//40),
                            minLineLength=w*.045, maxLineGap=max(2, w//110))
    if lines is None:
        return []
    edges = []
    for line in lines[:160, 0]:
        u, v = line.astype(float).reshape(2, 2).T
        down = sin(pitch) + cos(pitch)*(v-h/2)/f
        if down.min() < .04:
            continue
        scale = .103 / down
        x = camera_x + scale*(cos(pitch) - sin(pitch)*(v-h/2)/f)
        y = scale*(w/2-u)/f
        if (x.min() > .2 and x.max() < 2.6 and .12 < y.min() < .52
                and .55 < y.max() < 1.18 and np.ptp(y) > .32
                and np.ptp(x) < .20*np.ptp(y)):
            edges.append((float(x.mean()), float(y.min()), float(y.max())))
    groups = []
    for edge in sorted(edges):
        if not groups or edge[0] - groups[-1][0][0] > .10:
            groups.append([])
        groups[-1].append(edge)
    if len(groups) != 3:
        return []
    x, lo, hi = np.array([np.median(g, axis=0) for g in groups]).T
    if not (np.all((np.diff(x) > .43) & (np.diff(x) < .64))
            and np.ptp(lo) < .17 and np.ptp(hi) < .20):
        return []
    y = float(np.median(lo + hi) / 2)
    return [((a + b)/2, y) for a, b in zip(x, x[1:])]


def parking_axis(frame, hfov, pitch, camera_x):
    """Estimate the bay centre and direction from its painted blue floor."""
    height, width = frame.shape[:2]
    focal = width / (2 * tan(hfov / 2))
    forward = np.linspace(0.14, 0.43, 21)
    lateral = np.linspace(-0.65, 0.65, 261)
    along = forward[:, None] - camera_x
    depth = cos(pitch) * along + sin(pitch) * 0.103
    px = width / 2 - focal * (lateral[None, :] + 0.00567) / depth
    py = height / 2 + focal * (cos(pitch) * 0.103 - sin(pitch) * along) / depth
    py = np.broadcast_to(py, px.shape)
    image = cv2.remap(frame, px.astype(np.float32), py.astype(np.float32), cv2.INTER_NEAREST)
    colour = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(colour, (90, 95, 65), (133, 255, 255))
    visible = (px >= 1) & (px < width - 1) & (py >= 1) & (py < height - 1)
    borders = ([], [])
    for distance, row, viewed in zip(forward, mask, visible):
        edges = np.flatnonzero(np.diff(np.r_[False, row != 0, False]))
        for lo, hi in zip(edges[::2], edges[1::2]):
            if not (hi - lo > 15 and lateral[lo] < 0.04 and lateral[hi - 1] > -0.04):
                continue
            if lo > 0 and viewed[lo - 1]:
                borders[0].append((distance, lateral[lo]))
            if hi < len(lateral) and viewed[hi]:
                borders[1].append((distance, lateral[hi - 1]))
            break

    estimates = []
    for side, points in zip((-1, 1), borders):
        if len(points) < 6:
            continue
        x, y = np.asarray(points).T
        best = np.zeros(len(x), dtype=bool)
        for i in range(len(x) - 5):
            for j in range(i + 5, len(x)):
                slope = (y[j] - y[i]) / (x[j] - x[i])
                if abs(slope) > 0.50:
                    continue
                agrees = np.abs(y - (y[i] + slope * (x - x[i]))) < 0.015
                if np.count_nonzero(agrees) > np.count_nonzero(best):
                    best = agrees
        if np.count_nonzero(best) < 6:
            continue
        slope, intercept = np.polyfit(x[best], y[best], 1)
        offset = intercept - side * 0.265
        if abs(offset) < 0.24:
            estimates.append((float(offset), float(slope), int(best.sum())))
    if not estimates:
        return None
    if len(estimates) == 2 and abs(estimates[0][0] - estimates[1][0]) < 0.07:
        offset = (estimates[0][0] + estimates[1][0]) / 2
        slope = (estimates[0][1] + estimates[1][1]) / 2
    else:
        offset, slope, _ = max(estimates, key=lambda fit: fit[2])
    return offset, atan2(slope, 1.0)


class MiddleSection:
    def __init__(self, hfov_deg=115., camera_pitch_deg=0., camera_x=0., scan_x=0.,
                 construction_slots=(), parking_dividers=False):
        if not (0 < hfov_deg < 175 and abs(camera_pitch_deg) < 45
                and isfinite(camera_x) and isfinite(scan_x)):
            raise ValueError('Invalid camera or lidar calibration')
        self.hfov = np.deg2rad(hfov_deg)
        self.pitch = np.deg2rad(camera_pitch_deg)
        self.camera_x = camera_x
        self.scan_x = scan_x
        self.parking_dividers = parking_dividers
        self.construction_slots = tuple(construction_slots)
        if self.construction_slots and (
            len(self.construction_slots) != 3 or not all(map(isfinite, self.construction_slots))
            or sorted(self.construction_slots) != list(self.construction_slots)
        ):
            raise ValueError('Expected three ordered construction slots')
        self.stage = 'construction_search'
        self.blocks = 0
        self.side = None
        self.road = None
        self.road_localized = False
        self.road_candidate = None
        self.candidate = None
        self.matches = 0
        self.seen_flank = False
        self.cells = []
        self.mouth_candidate = None
        self.free_votes = 0
        self.free_choice = None
        self.hold_since = None
        self.hold_pose = None
        self.parking_axis_world = None
        self.parking_depth_anchor = None
        self.last_time = None

    def step(self, frame, ranges, angle_min, increment, pose, speed_mps, now_s, lane_cmd):
        """One new BGR frame, fresh planar scan/odom; return stage, v, w, done."""
        if (not all(isfinite(x) for x in (*pose, now_s, speed_mps, angle_min, increment))
                or increment == 0 or frame is None or not len(ranges)):
            self.hold_since = None
            return self.stage, 0., 0., False
        if self.last_time is not None and (now_s <= self.last_time or now_s-self.last_time > 0.4):
            self.hold_since = None
            self.free_votes = self.matches = 0
            self.mouth_candidate = None
            self.last_time = now_s
            return self.stage, 0., 0., False
        self.last_time = now_s
        scan = Scan(ranges, angle_min, increment, self.scan_x)
        lane = lane_cmd if lane_cmd is not None else (0., 0.)
        if self.stage.startswith('construction'):
            command = self.construction(frame, scan, pose, lane)
        else:
            command = self.parking(frame, scan, pose, speed_mps, now_s, lane)
        return self.stage, *command, self.stage == 'middle_done'

    def block_in_slot(self, scan, pose):
        x0, y0 = local(self.road, pose)
        angle = pose[2] - self.road[2]
        x = x0 + cos(angle) * scan.xy[:, 0] - sin(angle) * scan.xy[:, 1]
        y = y0 + sin(angle) * scan.xy[:, 0] + cos(angle) * scan.xy[:, 1]
        slot = self.construction_slots[self.blocks]
        aligned = (np.abs(x - slot) < 0.12) & (np.abs(y) < 0.30)
        sides = [y[aligned & (sign * y > 0.07)] for sign in (-1, 1)]
        if (len(sides[0]) >= 3) == (len(sides[1]) >= 3):
            return None
        points = max(sides, key=len)
        return world(self.road, slot, float(np.clip(np.median(points), -0.21, 0.21)))

    def construction(self, frame, scan, pose, lane):
        if self.stage == 'construction_search':
            if self.road is not None and self.construction_slots:
                if not self.road_localized:
                    spacing = self.construction_slots[1] - self.construction_slots[0]
                    measured = construction_road(scan, pose, self.road[2], spacing)
                    if measured is None:
                        self.road_candidate = None
                        return min(lane[0], 0.09), lane[1]
                    previous = self.road_candidate
                    self.road_candidate = measured
                    if (previous is None or hypot(measured[0] - previous[0],
                                                  measured[1] - previous[1]) > 0.10
                            or abs(wrap(measured[2] - previous[2])) > 0.10):
                        return 0., 0.
                    self.road = measured
                    self.construction_slots = tuple(x - self.construction_slots[0]
                                                    for x in self.construction_slots)
                    self.road_localized = True
                centre = self.block_in_slot(scan, pose)
                if centre is None:
                    self.matches = 0
                    x, _ = local(self.road, pose)
                    if self.construction_slots[self.blocks] - x < 0.37:
                        return 0., 0.
                    return min(lane[0], 0.10), lane[1]
            else:
                observed, hit = block(frame, scan, self.hfov, self.camera_x)
                if hit is None:
                    self.matches = 0
                    # Continue along the lane to bring a distant panel into scan range.
                    return (min(lane[0], 0.10), lane[1]) if observed else lane
                centre = world(pose, *hit)
            if self.candidate is None or hypot(centre[0]-self.candidate[0],
                                               centre[1]-self.candidate[1]) > 0.12:
                self.matches = 0
            self.candidate = centre
            self.matches += 1
            if self.matches < 2:
                return 0., 0.
            road = self.road or pose
            x, y = local(road, centre)
            if not 0.035 < abs(y) < 0.40:
                return 0., 0.
            if self.blocks and (x < self.box[0] + 0.27 or y * self.side > 0):
                return 0., 0.
            self.road = road
            self.side = 1 if y > 0 else -1
            self.target_y = -self.side * 0.165
            car_x, car_y = local(self.road, pose)
            if self.blocks and x - car_x < 0.42:
                # Leave a larger fore-aft gap before swinging the longer rear
                # of the chassis past the second block.
                rear_clearance = 0.19 if self.blocks == 2 else 0.15
                between_boxes = (self.box[0] + x) / 2 + rear_clearance
                # Aim past the midpoint so the rear-mounted lidar clears the previous box.
                self.shift_heading = self.road[2] + atan2(
                    self.target_y - car_y, between_boxes - car_x)
                self.stage = 'construction_shift'
            else:
                self.stage = 'construction_bypass'
            self.box = x, y
            self.seen_flank = False

        x, y = local(self.road, pose)
        if self.stage == 'construction_shift':
            # The next box may already face the car. Change sides between boxes
            # before driving forwards into the lidar's protected sector.
            y_error = (self.target_y - y) * -self.side
            if y_error > -0.003:
                aligned = abs(wrap(self.shift_heading - pose[2])) < 0.08
                return (0.09 if aligned else 0.0), turn(pose, self.shift_heading)[1]
            self.stage = 'construction_bypass'

        bx, by = self.box
        # Confirm the same object on our flank while the base passes it.
        predicted = local(pose, world(self.road, bx, by))
        near_box = np.linalg.norm(scan.xy - predicted, axis=1) < 0.15
        if abs(x-bx) < 0.20 and np.count_nonzero(near_box) >= 2:
            self.seen_flank = True
        if x >= bx + 0.20:
            if not self.seen_flank or (y - by) * -self.side < 0.20:
                return 0., 0.
            self.blocks += 1
            self.candidate = None
            self.matches = 0
            self.stage = 'parking_search' if self.blocks == 3 else 'construction_search'
            return 0., 0.
        lead = bx - 0.28 if x < bx - 0.33 else bx + 0.24
        return steer(pose, world(self.road, lead, self.target_y))

    def observe_cells(self, frame, pose):
        centres = parking_cells(frame, self.hfov, self.pitch, self.camera_x,
                                allow_clipped_pair=bool(self.construction_slots)
                                and not self.parking_dividers)
        if self.parking_dividers and len(centres) != 2:
            projected = divider_cells(frame, self.hfov, self.pitch, self.camera_x)
            if projected:
                self.mouth_candidate = None
                centres = projected
            elif not centres and not self.cells:
                pair = parking_mouth(frame, self.hfov, self.pitch, self.camera_x)
                observed = [world(pose, *pt) for pt in pair]
                previous = self.mouth_candidate
                self.mouth_candidate = observed
                if observed and previous and all(hypot(x-a, y-b) < .065
                        for (x,y), (a,b) in zip(observed, previous)):
                    centres = pair
        if centres:
            self.mouth_candidate = None
        for centre in centres:
            point = world(pose, *centre)
            if not any(hypot(a-point[0], b-point[1]) < 0.24 for a, b in self.cells):
                self.cells.append(point)

    def choose_bay(self, scan, pose):
        # Validate two neighbouring cells along the road and positive marker evidence.
        if len(self.cells) != 2:
            return None
        centres = sorted(self.cells, key=lambda p: local(pose, p)[0])
        delta = local((centres[0][0], centres[0][1], pose[2]), centres[1])
        if not (0.42 < delta[0] < 0.68 and abs(delta[1]) < 0.15):
            return None
        occupied, clear = [], []
        for i, centre in enumerate(centres):
            x, y = local(pose, centre)
            if y < 0.25:
                return None
            inside = ((np.abs(scan.xy[:, 0] - x) < 0.22) &
                      (np.abs(scan.xy[:, 1] - y) < 0.29))
            if np.count_nonzero(inside) >= 3:
                occupied.append(i)
            ray_x = x - scan.offset_x
            distance = hypot(ray_x, y)
            if scan.clear(atan2(y, ray_x), atan2(0.13, distance), distance + 0.12):
                clear.append(i)
        if len(occupied) == 1 and (1 - occupied[0]) in clear:
            return centres[1 - occupied[0]]
        return None

    def parking(self, frame, scan, pose, speed, now, lane):
        if self.stage == 'parking_search':
            self.observe_cells(frame, pose)
            choice = self.choose_bay(scan, pose)
            if choice is None:
                self.free_votes = 0
                if len(self.cells) >= 2 or any(local(pose, p)[0] < 0.26 for p in self.cells):
                    return 0., 0.
                return lane
            self.free_votes = self.free_votes + 1 if self.free_choice == choice else 1
            self.free_choice = choice
            if self.free_votes < 2:
                return 0., 0.
            # The line between bay centres is parallel to the adjacent lane.
            first, second = sorted(self.cells, key=lambda p: local(pose, p)[0])
            self.heading = atan2(second[1]-first[1], second[0]-first[0])
            road_pose = (*pose[:2], self.heading)
            along, _ = local(road_pose, choice)
            self.mouth = world(road_pose, along, 0.)
            self.parking_depth_anchor = choice
            self.stage = 'parking_align'
        if self.stage == 'parking_align':
            x, y = local(pose, self.mouth)
            if hypot(x, y) > 0.035:
                if x < -0.025:
                    return 0., 0.
                return steer(pose, self.mouth)
            self.stage = 'parking_turn_in'
        if self.stage == 'parking_turn_in':
            h = self.heading + pi/2
            if abs(wrap(h-pose[2])) > 0.045:
                return turn(pose, h)
            self.stage = 'parking_enter'
        if self.stage == 'parking_enter':
            target = self.free_choice
            if self.construction_slots:
                axis = parking_axis(frame, self.hfov, self.pitch, self.camera_x)
                if axis is not None and abs(wrap(pose[2] + axis[1] - self.heading - pi / 2)) < 0.35:
                    origin = world(pose, 0., axis[0])
                    self.parking_axis_world = (*origin, pose[2] + axis[1])
                if self.parking_axis_world is not None:
                    depth, _ = local(self.parking_axis_world, self.parking_depth_anchor)
                    target = world(self.parking_axis_world, depth, 0.)
                    self.free_choice = target
            dx, dy = local(pose, target)
            if self.parking_axis_world is not None:
                depth, offset = local(self.parking_axis_world, pose)
                remaining = local(self.parking_axis_world, target)[0] - depth
                heading = wrap(self.parking_axis_world[2] - pose[2]) - atan2(offset, 0.30)
                if remaining > 0.037:
                    if not scan.clear(0., 0.33, min(remaining + 0.10, 0.30)):
                        return 0., 0.
                    speed = min(0.12, max(0.035, remaining * 0.65))
                    return speed, float(np.clip(2.6 * heading, -0.72, 0.72))
                if abs(wrap(self.parking_axis_world[2] - pose[2])) > 0.045:
                    return turn(pose, self.parking_axis_world[2])
            elif hypot(dx, dy) > 0.035:
                if dx < 0 or not scan.clear(atan2(dy, dx), 0.30, min(hypot(dx, dy)+0.05, 0.30)):
                    return 0., 0.
                return steer(pose, target)
            self.stage = 'parking_hold'
        if self.stage == 'parking_hold':
            tolerance = 0.09 if self.parking_axis_world is not None else 0.06
            if hypot(*local(pose, self.free_choice)) > tolerance:
                self.stage = 'parking_enter'
                self.hold_since = None
                return 0., 0.
            if self.hold_since is None or abs(speed) > 0.01 or (
                hypot(*local(self.hold_pose, pose)) > 0.008
                or abs(wrap(pose[2]-self.hold_pose[2])) > 0.025
            ):
                self.hold_since = now if abs(speed) <= 0.01 else None
                self.hold_pose = pose
            elif now - self.hold_since >= 2.5:
                self.stage = 'parking_reverse'
            return 0., 0.
        if self.stage == 'parking_reverse':
            dx, dy = local(pose, self.mouth)
            distance = hypot(dx, dy)
            if distance > 0.035:
                if dx > 0 or not scan.clear(atan2(dy, dx), 0.55, min(distance + 0.16, 0.38)):
                    return 0., 0.
                return steer(pose, self.mouth, reverse=True)
            self.stage = 'parking_turn_out'
        if self.stage == 'parking_turn_out':
            if abs(wrap(self.heading-pose[2])) > 0.045:
                return turn(pose, self.heading)
            if lane[0] > 0:
                self.stage = 'middle_done'
        return 0., 0.
