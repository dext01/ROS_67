"""Sambuca72/Ros2_bibika_rover real-track 188c59f. No ROS publishers or arming."""
from types import SimpleNamespace
import math
import numpy as np
import cv2
from .control import scan_fault, slalom_scan_fault, box_sweep_blocked, construction_obstacle
from .gate import GateWatch
from . import bay_vision
from .slalom import BOX_DEPTH, BoxTracker, SlalomPath, find_boxes, lane_points, pair_side, close_pair
from .vision_track import (
    _straight_tapes,
    annotate_frame,
    curve_consensus,
    detect_blue_parking,
    detect_finish_line,
    finish_on_bend,
    detect_gate_bar,
    detect_green,
    detect_lane_road,
    detect_stripes,
    detect_white_stopline,
)
def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_odom(odom):
    q = odom.pose.pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def scan_points_robot(scan, laser_x=-0.13):
    """Return Nx2 array of (x, y) in robot base_link frame (+x forward, +y left)."""
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float32)
    idx = np.flatnonzero(valid)
    angles = scan.angle_min + idx * scan.angle_increment + math.pi
    r = ranges[valid]
    x = laser_x + r * np.cos(angles)
    y = r * np.sin(angles)
    return np.column_stack((x, y))


def sprint_clear(pts, laser_x):
    """Check the near rectangle, then count rays crossing its far edge."""
    stop_x, half_width = .53, .17
    x, y = pts.T
    if np.any((x > .06) & (x < stop_x) & (np.abs(y) <= half_width)):
        return False
    # A distant wall can lie outside the rectangle even when its rays pass
    # through the road ahead. Only finite returns provide evidence of space.
    far = (x >= stop_x) & np.isfinite(x) & np.isfinite(y)
    projected = y[far] * (stop_x - laser_x) / (x[far] - laser_x)
    return (np.count_nonzero((projected >= -half_width) & (projected < -.05)) >= 2
            and np.count_nonzero(np.abs(projected) <= .05) >= 2
            and np.count_nonzero((projected > .05) & (projected <= half_width)) >= 2)


def corridor_distance(pts, half_y, min_points=2, x_min=0.07, x_max=3.0):
    """Closest x distance in [x_min, x_max] x [-half_y, +half_y]."""
    if pts.shape[0] == 0:
        return float("inf"), 0
    m = (pts[:, 0] > x_min) & (pts[:, 0] <= x_max) & (np.abs(pts[:, 1]) <= half_y)
    xs = pts[m, 0]
    if xs.size < min_points:
        return float("inf"), int(xs.size)
    xs_s = np.sort(xs)
    return float(xs_s[min(1, xs_s.size - 1)]), int(xs.size)


def detect_nearest_box_cluster(pts, x_min=0.12, x_max=0.95, half_y=0.26, min_points=4):
    """Return (x_front, y_mean, count) of the closest obstacle cluster in front of robot."""
    if pts.shape[0] == 0:
        return None
    m = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (np.abs(pts[:, 1]) <= half_y)
    sub = pts[m]
    if sub.shape[0] < min_points:
        return None
    x_min_val = float(np.percentile(sub[:, 0], 10))
    # Keep points belonging to the nearest box (within +0.18 m depth of its front face)
    near = sub[sub[:, 0] <= x_min_val + 0.18]
    if near.shape[0] < min_points:
        return None
    return float(np.percentile(near[:, 0], 15)), float(np.median(near[:, 1])), int(near.shape[0])


def count_points_box(pts, x0, x1, y0, y1):
    if pts.shape[0] == 0:
        return 0
    m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    return int(np.count_nonzero(m))


def compute_slalom_gap(pts, v_lat, dyaw_w, lane_half=0.31, max_amp=0.165):
    """Follow-the-Gap inside the 65cm lane: find closest blocking box ahead and center of widest free gap.

    Ignores boxes that are already beside the robot's front bumper (u < 0.13 and laterally clear >= 0.14m)
    so the rover starts smoothly transitioning to the next box 15-20cm earlier.
    Returns (v_ref, (bu, by_med, gap_side)) or (None, None) if no box in [0.04, 0.72]m.
    """
    if pts.shape[0] == 0:
        return None, None
    cd, sd = math.cos(dyaw_w), math.sin(dyaw_w)
    u_pts = pts[:, 0] * cd - pts[:, 1] * sd
    y_pts = v_lat + pts[:, 0] * sd + pts[:, 1] * cd
    # Keep points ahead of bumper (u >= 0.13) OR still blocking our path at close range
    m_ahead = (u_pts >= 0.13) & (u_pts <= 0.72) & (np.abs(y_pts) <= lane_half)
    m_close_block = (u_pts >= 0.04) & (u_pts < 0.13) & (np.abs(y_pts - v_lat) < 0.14)
    m_box = m_ahead | m_close_block
    sub_u = u_pts[m_box]
    sub_y = y_pts[m_box]
    if sub_u.size < 4:
        return None, None
    u_near = float(np.percentile(sub_u, 10))
    near_m = sub_u <= u_near + 0.18
    if int(np.count_nonzero(near_m)) < 4:
        return None, None
    ny = sub_y[near_m]
    bu = float(np.percentile(sub_u[near_m], 15))
    y_lo = float(np.percentile(ny, 10))
    y_hi = float(np.percentile(ny, 90))
    y_med = float(np.median(ny))

    # Compare free gap width on left [y_hi .. +lane_half] vs right [-lane_half .. y_lo]
    gap_l = lane_half - y_hi
    gap_r = y_lo - (-lane_half)
    if gap_l >= gap_r:
        v_target = 0.5 * (y_hi + lane_half)
        v_target = max(0.115, min(max_amp, v_target))
        return v_target, (bu, y_med, "L")
    v_target = 0.5 * (-lane_half + y_lo)
    v_target = min(-0.115, max(-max_amp, v_target))
    return v_target, (bu, y_med, "R")


def slalom_exit_clear(pts, v_lat, dyaw):
    """Require both the current path and the return to lane centre to be clear."""
    if not (abs(dyaw) <= .18 and abs(v_lat) <= .17) or not len(pts):
        return False
    x, y = pts.T
    if not np.all(np.isfinite(pts)):
        return False
    # Positive evidence beyond the gap search, including both sides of the nose.
    far = y[(x > .80) & (np.abs(y) < .125)]
    if far.size < 3 or not (np.any(far < 0) and np.any(far > 0)):
        return False
    # The wheels span +/- .124 m. Check individual returns, including ones
    # too sparse to form a box. Keep clearance beside the trailing chassis.
    if np.any((x >= -.24) & (x <= 0.) & (np.abs(y) <= .14)):
        return False
    if np.any((x > 0.) & (x <= .80) & (np.abs(y) <= .19)):
        return False
    c, s = math.cos(dyaw), math.sin(dyaw)
    ahead = x * c - y * s
    side = v_lat + x * s + y * c
    return not np.any((ahead > 0.) & (ahead <= .72)
                      & (side >= min(v_lat, 0.) - .165)
                      & (side <= max(v_lat, 0.) + .165))


def limit_transition_turn(turn, pts, passes, u, heading):
    """Keep the trailing corner of the previous box outside the turn.

    Detection of the next gap can precede clearance of the previous box.
    Check it even during a brief gap dropout. Use the measured rays in the
    axle frame, with odometry only to identify the preceding station.
    """
    if len(passes) not in (2, 3) or not turn or not len(pts):
        return turn
    previous, station = passes[-2]
    side, target = passes[-1]
    sign = 1. if side == "L" else -1.
    if (previous == side or sign * turn <= 0. or not .30 <= target - station <= .68
            or not -.19 <= u - station <= .23):
        return turn
    x, y = pts.T
    along = u + x * math.cos(heading) - y * math.sin(heading)
    inside = sign * y
    mask = ((abs(along - station) <= .18) & (x >= 0.) & (x <= .22)
            & (inside > 0.) & (inside <= .25))
    if not np.any(mask):
        return turn
    # Rotating in place is the conservative case for an inside corner
    # ahead of the axle. Reserve 20 mm beyond the 136 mm swept half-width.
    # Allow for steering lag before the independent 0.6 s stop prediction.
    a, b = x[mask], inside[mask]
    margin = np.arctan2(b, a) - np.arcsin(np.minimum(1., .156 / np.hypot(a, b)))
    limit = max(0., float(margin.min()) / .90)
    return sign * min(abs(turn), limit)


def third_box_approach(turn, pts, passes, gap, u, lateral, heading):
    """Correct the approach before a corner reaches the forward stop sector."""
    if len(passes) != 3 or gap is None:
        return turn
    distance, box_y, side = gap
    away = 1. if side == "L" else -1.
    angle = away * heading
    if not (passes[-1][0] == side and .12 <= distance <= .46
            and abs(u + distance - passes[-1][1]) <= .10
            and away * box_y < 0. and .25 <= angle <= .72):
        return turn
    # Project the padded nose and the next 6 cm of travel onto the lane.
    if away*lateral + .145*math.sin(angle) + .136*math.cos(angle) >= .30:
        return turn
    x, y = pts.T
    toward = -away*y
    if np.any((x >= -.24) & (x <= .42) & (toward >= -.18)
              & ((toward <= .065) | ((x <= .22) & (toward <= .136)))):
        return turn
    along = x*math.cos(angle) + toward*math.sin(angle)
    face = ((x > .02) & (x < .48) & (toward > .065) & (toward < .24)
            & (np.abs(along-distance) < .08))
    if np.count_nonzero(face) < 4:
        return turn
    # Tangent to the innermost measured point, allowing for the wheel width
    # and a margin. Keep the turn bounded and leave the stop checks intact.
    i = np.flatnonzero(face)[np.argmin(toward[face])]
    if toward[i] >= .18:
        return turn
    correction = math.asin(min(1., .163 / math.hypot(x[i],toward[i]))) - math.atan2(toward[i],x[i])
    desired = min(.68, angle + correction) if distance >= .25 else angle - min(.15, max(0., (toward[i]-.151) / max(.04, x[i])))
    rate = min(.25, 1.85*(desired-angle))
    return away * max(away*turn, rate)


def third_box_turn(turn, pts, passes, gap, u, lateral, heading):
    """Unwind more slowly when the near corner of box three is still ahead."""
    if len(passes) != 3 or gap is None or gap[2] != passes[-1][0]:
        return turn
    distance, box_y, side = gap
    away = 1. if side == "L" else -1.
    # Never choose a different gap, reverse the turn, or interfere with
    # steering away from the box. Exclude new clusters beyond box three.
    if not (.12 <= distance <= .43 and u < passes[-1][1]
            and abs(u + distance - passes[-1][1]) <= .10
            and away * box_y < 0. and away * turn < 0.
            and 0. < away * heading <= .55):
        return turn
    # Stay inside the 31 cm half-lane, including the projected nose and
    # the padded half-width. Never hold a diagonal past 12 cm of offset.
    if away * lateral >= .12 or away * (lateral + .14 * math.sin(heading)) >= .17:
        return turn
    x, y = pts.T
    toward_box = -away * y
    if np.any((x >= -.24) & (x <= .40) & (toward_box <= .136) & (toward_box >= -.17)):
        return turn
    near = toward_box[(x > .02) & (x <= .40) & (toward_box > 0.) & (toward_box <= .22)]
    if near.size < 3:
        return turn
    # Require support from the face, but use its innermost ray. The swept
    # footprint also checks every ray. Leave 24 mm beyond the 136 mm pad
    # before curving back. Restore nominal steering by 190 mm.
    corner = float(near.min())
    gain = max(0., min(1., (corner - .160) / .030))
    return turn * gain


def edge_box_side(faces, divider, spacing):
    """Vote only on a continuous box face ending on the 20 mm white stripe.

    Positive selects the far bay. Use the raw extreme rays here, not trimmed
    percentiles. Any return beyond the stripe on the free side vetoes the vote.
    """
    if len(faces) < 8:
        return 0
    near, far = np.asarray(faces[-8:]).T
    if max(np.ptp(near), np.ptp(far)) > .045:
        return 0
    if near.min() >= divider-.010 and far.max() < divider+spacing:
        return -1
    if far.max() <= divider+.010 and near.min() > divider-spacing:
        return 1
    return 0


class ParkingTarget:
    """Choose the empty side with lidar. Only paint and odometry set the aim."""
    def __init__(self, cfg):
        self.spacing = cfg["park_bay_spacing"]
        self.arc = cfg["park_arc_east_m"]
        require(.46 <= self.spacing <= .58 and .10 <= self.arc <= .18, "parking geometry")
        self.focal = cfg["park_focal_px"]
        self.horizon = cfg["park_horizon_px"]
        self.lens = tuple(cfg['park_lens'])
        if self.lens:
            require(len(self.lens) == 7 and all(math.isfinite(n) for n in self.lens)
                    and .07 <= self.lens[0] <= .13 and 288 <= self.lens[1] <= 352
                    and 210 <= self.lens[2] <= 270 and max(map(abs, self.lens[3:5])) <= .15
                    and 0 <= self.lens[5] <= .2 and 0 <= self.lens[6] <= .04, "parking geometry")
        require(170 <= self.focal <= 340 and 150 <= self.horizon <= 255, "parking geometry")
        self.use_dimensions = False
        self.bay_width = cfg.get("park_blue_width_m", .52)
        self.bay_length = cfg.get("park_blue_length_m", .68)
        self.side_source = self.back_source = self.entry_source = None
        self.divider_horizon = self.horizon
        if (self.lens and not cfg.get('auto_start_pitch')
                and self.horizon == cfg.get('fixed_start_horizon_px')):
            self.use_dimensions = True
            require(.50 <= self.bay_width <= self.spacing and .65 <= self.bay_length <= .71, "parking geometry")
            self.divider_horizon = cfg.get('park_fixed_divider_px', self.horizon)
            self.horizon = cfg.get('park_fixed_borders_px', self.horizon)
            for value in (self.divider_horizon, self.horizon):
                require(150 <= value <= 255 and abs(value - cfg['park_horizon_px']) <= 5,
                        "parking projection outside calibration")
        self.last_scan = self.last_stamp = self.last_frame = None
        self.centres = []
        self.edge_faces = []
        self.dividers = []
        self.divider_origins = []
        self.marker_origins, self.markers = [], []
        self.anchor = self.marker = None
        self.anchor_conflict = False
        self.approach_turn = False
        self.straight_index = None
        self.straight_aligned = True
        self.axes, self.widths, self.starts, self.ends = [], [], [], []
        self.target = self.initial = self.divider = self.free = None
        self.entrance = self.back = None
        self.last_axis = self.last_back = None
        self.entry_confirmed = self.waited_for_paint = False
        self.width = self.spacing - .02

    def search_stats(self, east):
        origins, lines = self.divider_origins, self.dividers
        return dict(park_east_m=round(float(east), 3), park_line_frames=len(lines),
                    park_line_travel_m=round(float(origins[-1]-origins[0]), 3) if lines else 0.,
                    park_line_spread_m=round(float(max(lines)-min(lines)), 3) if lines else None,
                    park_line_last_m=round(float(lines[-1]), 3) if lines else None,
                    park_lidar_scans=len(self.centres), park_edge_scans=len(self.edge_faces),
                    park_straight_from=self.straight_index, park_straight_ok=self.straight_aligned,
                    park_divider_m=self.divider, park_anchor=self.anchor,
                    park_marker_m=self.marker, park_marker_frames=len(self.markers),
                    park_free=self.free, park_projection_px=self.divider_horizon)

    def side_margin(self, east, heading):
        c, s = math.cos(heading), math.sin(heading)
        error = east - self.target
        extent = max(abs(error + .048*c), abs(error - .231*c)) + .11025*abs(s)
        return self.width/2 - extent

    def road_anchor(self, frame, east, heading):
        distance = bay_vision.road_marker(
            frame, heading, self.focal, self.divider_horizon, self.lens)
        if distance is not None and .50 < east + distance < .94:
            self.markers.append(east + distance)
            self.marker_origins.append(east)
        self.marker = None
        if (len(self.markers) >= 5 and 0 <= east - self.marker_origins[-1] <= .045
                and bay_vision.stationary_divider(self.marker_origins, self.markers)):
            self.marker = bay_vision.stable(self.markers, tolerance=.035)
        if self.marker is None:
            if self.anchor_conflict:
                self.divider, self.anchor = None, "conflict"
            return
        # Never turn on conflicting landmarks. A single stray observation
        # cannot overrule a stationary track of the independent road marker.
        ref = self.divider
        if ref is None and len(self.dividers) >= 3:
            ref = float(np.median(self.dividers[-9:]))
        if ref is not None:
            self.anchor_conflict = abs(ref - self.marker) > .035
        if self.anchor_conflict:
            self.divider, self.anchor = None, "conflict"
            return
        self.anchor = "road+blue" if self.divider is not None else "road"
        self.divider = self.marker

    def observe(self, scan, pts, east, heading, frame, *, left_only=False):
        if self.target is None and frame is not self.last_frame:
            self.last_frame = frame
            # On No. 10 the bend can continue past 10 cm. Anchor the second
            # track only once, on the first aligned frame after this distance.
            # Never move its origin to discard an outlier or a second turn.
            aligned = abs(heading) <= .10
            if self.straight_index is None:
                if east < .10:
                    self.approach_turn |= not aligned
                elif aligned:
                    self.straight_index = len(self.dividers)
            else:
                self.straight_aligned &= aligned
            estimate = bay_vision.divider(frame, heading, self.focal, self.divider_horizon, self.lens)
            if estimate is not None and .50 < east+estimate < .94:
                self.dividers.append(east+estimate)
                self.divider_origins.append(east)
            self.divider = None
            if bay_vision.stationary_divider(self.divider_origins, self.dividers):
                self.divider = bay_vision.stable(self.dividers, tolerance=.035)
            elif self.approach_turn and self.straight_aligned and self.straight_index:
                i = self.straight_index
                # Same minimum travel, count, spread and drift checks.
                if bay_vision.stationary_divider(self.divider_origins[i:], self.dividers[i:]):
                    self.divider = bay_vision.stable(self.dividers[i:], tolerance=.035)
            self.anchor = "blue" if self.divider is not None else None
            if self.use_dimensions:
                self.road_anchor(frame, east, heading)
        c, s = math.cos(heading), math.sin(heading)
        x, y = pts.T
        u, v = east + x*c - y*s, x*s + y*c
        face = u[(v >= .28) & (v <= 1.05) & (u >= .03) & (u <= 1.47)]
        stamp = getattr(getattr(scan, "header", None), "stamp", None)
        key = None if stamp is None else (stamp.sec, stamp.nanosec)
        fresh = scan is not self.last_scan and (key is None or self.last_stamp is None or key > self.last_stamp)
        if self.target is None and fresh:
            self.last_scan = scan
            self.last_stamp = key
            evidence = False
            if len(face) >= 5:
                lo, hi = np.percentile(face, [5, 95])
                if .025 <= hi-lo <= .34:
                    # Use percentiles only for cluster size. Trimming off
                    # the corner here could bypass the eight-scan stripe check.
                    self.centres.append((float(face.min()), float(face.max())))
                    evidence = True
            if not evidence:
                self.centres.clear()
            if (evidence and len(face) >= 10 and .15 <= np.ptp(face) <= .28
                    and np.diff(np.sort(face)).max() <= .055):
                self.edge_faces.append((float(face.min()), float(face.max())))
            else:
                self.edge_faces.clear()
            if east >= .17 and len(self.centres) >= 3 and self.divider is not None:
                # The marker can be anywhere inside a bay. A straddling or
                # ambiguous cluster does not grant permission to turn.
                votes = []
                for lo, hi in self.centres[-12:]:
                    if lo > self.divider+.01 and hi < self.divider+self.spacing+.035:
                        votes.append(-1)
                    elif hi < self.divider-.01 and lo > self.divider-self.spacing-.035:
                        votes.append(1)
                    else:
                        votes.append(0)
                side = votes[-1] if votes.count(votes[-1]) >= max(3, .75*len(votes)) else 0
                if not side and self.lens:
                    edge = edge_box_side(self.edge_faces, self.divider, self.spacing)
                    if edge and -edge not in votes:
                        side = edge
                if side:
                    self.free = 'left' if side < 0 else 'right'
                    # Centre-to-centre pitch includes the painted divider:
                    # 52 cm of blue + 2 cm of paint. Start turning one arc early.
                    self.initial = self.target = self.divider + side*self.spacing/2
        if left_only and (self.free == 'right' or self.target is None and east >= .28):
            # Do not leave the through lane when the first bay cannot be selected.
            return False
        if self.target is None:
            require(east < .28 or not self.anchor_conflict, "parking markers disagree")
            require(east < .28 or self.divider is not None, "parking divider not visible")
            require(east < .28, "parking box not confirmed")
            return False
        if east < self.target - self.arc:
            return False
        require(east <= self.target - self.arc + .055, "parking turn missed")
        require(len(pts) >= 5 and np.count_nonzero(abs(face-self.target) < .165) < 3,
                "parking bay blocked")
        return True

    def update(self, frame, east, heading, depth, now):
        if frame is self.last_frame:
            return
        self.last_frame = frame
        args = (frame, heading, self.focal, self.horizon, self.lens)
        side, back_source = 'both', 'centre'
        if self.use_dimensions:
            tracking = (depth > .45 and self.confirmed(now)
                        and self.back_source != 'length')
            offset, width, entrance, back, side, back_source = bay_vision.borders(
                *args, bay_width=self.bay_width,
                tracked_back=self.back-depth if tracking else None)
        else:
            offset, width, entrance, back = bay_vision.borders(*args)
        if offset is None or abs(east + offset - self.initial) > .105:
            return
        if side != 'both' and (abs(heading-math.pi/2) > .18 or
                               abs(east+offset-self.initial) > .075):
            return
        self.axes.append(east + offset)
        self.widths.append(width)
        if entrance is not None:
            self.starts.append(depth + entrance)
        if back is not None:
            self.ends.append(depth + back)
        axis = bay_vision.stable(self.axes)
        span = bay_vision.stable(self.widths)
        if axis is not None and span is not None and abs(axis-east-offset) < .035:
            self.target = axis
            self.width = min(span,self.spacing)
            self.last_axis = now
            self.side_source = side
        start = bay_vision.stable(self.starts)
        far = bay_vision.stable(self.ends, tolerance=.045)
        if start is not None:
            self.entrance = start
            self.entry_source = 'paint'
        if far is not None and back is not None and abs(far-depth-back) < .045:
            self.back = far
            self.last_back = now
            self.back_source = back_source
        if not self.use_dimensions or self.last_axis != now:
            return
        # Only range measurements from the image enter starts/ends. A derived
        # endpoint may never prove its own position or renew a stale axis.
        if start is not None and far is not None and not .57 <= far-start <= .79:
            self.last_axis = None
            return
        if start is not None and (self.last_back is None or now-self.last_back > .45):
            self.back = start + self.bay_length
            self.back_source = 'length'
        elif (far is not None and self.last_back == now and start is None
              and self.entry_source != 'paint'):
            self.entrance = far - self.bay_length
            self.entry_source = 'length'
        if self.entrance is not None and self.back is not None:
            # A measured conflict must veto the model, never be hidden by it.
            if (not .57 <= self.back-self.entrance <= .79
                    or (back is not None and not .57 <= depth+back-self.entrance <= .79)
                    or (entrance is not None and not .57 <= self.back-depth-entrance <= .79)):
                self.last_axis = None

    def rebase(self, travel):
        """At the end of the turn, transition from the lane to the entry origin."""
        self.starts = [x-travel for x in self.starts]
        self.ends = [x-travel for x in self.ends]
        if self.entrance is not None:
            self.entrance -= travel
        if self.back is not None:
            self.back -= travel

    def confirmed(self, now):
        if self.last_axis is None or not 0. <= now-self.last_axis <= .45:
            return False
        if self.entrance is None or self.back is None or not .57 <= self.back-self.entrance <= .79:
            return False
        if self.use_dimensions:
            if not .10 <= self.entrance <= .44:
                return False
            if self.back_source == 'length':
                return self.entry_source == 'paint'
        return self.last_back is not None and 0. <= now-self.last_back <= .45

    def stop_depth(self, cfg, pivot):
        minimum = cfg["park_entry_dist"]
        if self.entrance is None or self.back is None:
            return minimum
        # Body centre trails the axle by 91.5 mm. Allow for coast after Hold.
        goal = .5*(self.entrance+self.back) + .0915 - cfg["park_coast_m"]
        # A restart after a stationary observation can increase the coast.
        reserve = .10 if self.waited_for_paint else .08
        return min(max(minimum, goal), minimum+.075, cfg['park_reverse_limit_m']-pivot-reserve)

    def longitudinal(self, depth, heading):
        s, c = math.sin(heading), abs(math.cos(heading))
        tail = depth - .231*s - .11025*c - self.entrance
        caster = depth - .168*s - self.entrance
        nose = self.back - depth - .048*s - .11025*c
        return tail, caster, nose


def parking_turn(heading, east_error, remaining):
    # A positive east error means the axle is to the right when facing north.
    offset = max(-.13, min(.13, 3.0*east_error))
    offset *= max(0., min(1., remaining / .16))
    return max(-.25, min(.25, 1.35 * wrap(math.pi/2 + offset - heading)))


class FirstBoxApproach:
    """Allow earlier alignment if the existing turn leads into the free gap."""
    def __init__(self):
        self.last_scan = None
        self.side = None
        self.count = 0
        self.stamp = None

    def ready(self, scan, now, pts, heading, steering, visible):
        if not (visible and steering is not None and abs(steering) < .25
                and abs(heading) <= .36 and steering * heading < 0):
            self.count = 0
            return False
        _, gap = compute_slalom_gap(pts, 0., heading)
        if not gap or not (.26 <= gap[0] <= .42 and .09 <= abs(gap[1]) <= .28
                           and gap[1] * heading > 0 and (gap[2] == "L") == (heading < 0)):
            self.count = 0
            return False
        if self.last_scan is not scan:
            if (self.side != gap[2] or self.stamp is None
                    or not 0 < now - self.stamp <= .20):
                self.count = 0
            self.last_scan, self.side, self.stamp = scan, gap[2], now
            self.count += 1
        return self.count >= 3 and 0 <= now - self.stamp <= .20


def third_box_offset(pts, passes, u, lateral, heading):
    """Estimate cross-track drift from the inner edges of two alternating blocks."""
    if len(passes) != 3 or not .30 <= passes[2][1]-u <= .46:
        return None
    away = 1. if passes[2][0] == 'L' else -1.
    if not .27 <= away*heading <= .72 or passes[1][0] == passes[2][0]:
        return None
    c, s = math.cos(heading), math.sin(heading)
    x,y = pts.T
    along = u + x*c - y*s
    cross = away*(lateral + x*s + y*c)
    prev = cross[(abs(along-passes[1][1]) < .135) & (cross > .09) & (cross < .39)]
    face = cross[(abs(along-passes[2][1]) < .09) & (abs(cross) < .35)]
    if len(prev) < 5 or len(face) < 10 or not .13 <= np.ptp(face) <= .23:
        return None
    low, high = float(np.percentile(face, 97)), float(np.percentile(prev, 3))
    if not .12 <= high-low <= .28 or not -.04 <= low <= .08:
        return None
    return away * min(.11, max(0., (low+high)/2))


class SlalomProgress:
    """Track three alternating obstacles in lane coordinates, in metres."""
    def __init__(self):
        self.offset = 0.
        self.offset_samples = []
        self.last_offset_scan = None
        self.passes = []
        self.pending = None
        self.clear_since = None

    def observe(self, now, u, gap, pts, v_lat, dyaw):
        # A side return must not become a fourth steering target. Leave the
        # normal gap follower untouched until the axle is beyond box three.
        if len(self.passes) == 3:
            if u < self.passes[-1][1] + .15 or not slalom_exit_clear(pts, v_lat, dyaw):
                self.clear_since = None
                return False, gap
            gap = None
        return self.update(now, u, gap), gap

    def update(self, now, u, gap):
        if gap is None:
            self.pending = None
            if self.clear_since is None:
                self.clear_since = now
            return (len(self.passes) == 3 and now - self.clear_since >= .35
                    and u >= self.passes[-1][1] + .30)
        self.clear_since = None
        distance, _, side = gap
        position = u + distance
        if self.passes and (self.passes[-1][0] == side or
                            position < self.passes[-1][1] + .18):
            self.pending = None
            return False
        if (self.pending and self.pending[0] == side
                and abs(position - self.pending[1]) <= .10
                and 0 < now - self.pending[2] <= .30):
            if len(self.passes) < 3:
                self.passes.append((side, position))
            self.pending = None
        else:
            self.pending = side, position, now
        return False


class FinishCrossing:
    """Localise the checker once, then propagate it using projected odometry."""

    HALF_BAND = .036
    HALF_TRACK = .0969
    WHEELBASE = .168

    def __init__(self):
        self.samples = []
        self.seam = None

    def observe(self, east, yaw, distance):
        if self.seam is not None:
            return
        if distance is None:
            self.samples.clear()
            return
        estimate = east + distance * math.cos(yaw)
        if any(abs(other - estimate) > .030 for _, other in self.samples):
            self.samples.clear()
        self.samples.append((east, estimate))
        self.samples = self.samples[-4:]
        if len(self.samples) >= 3 and east - self.samples[0][0] >= .010:
            self.seam = float(np.median([x for _, x in self.samples]))

    def clearances(self, east, yaw):
        """Contact points relative to the far (front) and near (rear) edges."""
        progress = east - self.seam
        front = progress - self.HALF_BAND - self.HALF_TRACK * abs(math.sin(yaw))
        rear = self.WHEELBASE * math.cos(yaw) - self.HALF_BAND - progress
        return front, rear


def safe_slalom_turn(scan, laser_x, linear, turn):
    """Keep the tracked path when safe. Prefer straight over an unsafe steering correction."""
    pts = scan_points_robot(scan, laser_x)
    def passes(w):
        pad = math.copysign(.04, w) if w else 0.
        return (not box_sweep_blocked(pts, linear, w, margin=.009, steps=16)
                and not construction_obstacle(pts, linear, w)
                and slalom_scan_fault(scan, math.pi, laser_x, linear, w) is None
                and slalom_scan_fault(scan, math.pi, laser_x, min(.09, linear + .008), w + pad) is None)
    if passes(turn):
        return turn
    if turn and passes(0.):
        return 0.
    # Sample both directions, favouring the smaller departure from the planned curve.
    for w in sorted((i*.03 for i in range(-10, 11) if i), key=lambda x: (abs(x-turn), abs(x))):
        if passes(w):
            return w
    # The caller and node independently reject a blocked command.
    return turn


# Первичные причины остановки миссии. Раньше все они сливались в «mission_stop».
STOP_TEXT = {
    "front_corridor": "Препятствие в коридоре перед бампером",
    "vision_timeout": "Разметка полосы не видна дольше допустимого",
    "gate_timeout": "Шлагбаум не открылся за отведённое время",
    "time_limit": "Истёк лимит времени попытки 240 с",
    "mission_error": "Проверка миссии не выполнена",
    "launch_stalled": "Нет продвижения после попыток тронуться",
    "slalom_too_tight": "Недостаточно места между блоками",
    "park_incomplete": "Недостаточная глубина въезда",
    "park_side_margin": "Малый расчётный зазор до края клетки",
}


class LaunchAssist:
    """Короткая просьба большей скорости, когда команда есть, а робот стоит.

    Автопилот даёт тягу kb*v. На 0,10 м/с её не хватает, чтобы стронуть колёса: по записям
    26 декабря робот стоял 1,5–5,7 с после каждой паузы, пока тягу не добавит интегратор.
    Запрос идёт только через уже разрешённые окна runtime и снимается, как только
    одометрия показала движение. Ни одна проверка препятствий не меняется.
    """

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("launch_assist", True))
        self.detect_s = float(cfg.get("launch_detect_s", 0.25))
        self.max_s = float(cfg.get("launch_max_s", 1.6))
        self.cooldown_s = float(cfg.get("launch_cooldown_s", 0.6))
        self.release_mps = float(cfg.get("launch_release_mps", 0.05))
        self.still_since = None
        self.active_since = None
        self.limit = int(cfg.get("launch_attempts", 2))
        self.timeout = float(cfg.get("launch_timeout_s", 6.))
        require(1 <= self.limit <= 3 and 2 <= self.timeout <= 8, "invalid launch speed")
        self.origin = None
        self.attempts = 0
        self.cooldown_until = -1.0
        self.count = 0

    def reset(self):
        self.still_since = self.active_since = None

    def overdue(self, now, x, y, yaw):
        """Сброс бюджета только после 25 мм чистого хода вперёд."""
        if self.origin is not None:
            t, x0, y0 = self.origin
            # Ось пересчитывается с текущим курсом на выходе из поворота.
            net = (x-x0)*math.cos(yaw) + (y-y0)*math.sin(yaw)
            if net < .025:
                return now-t >= self.timeout
        self.origin = (now, x, y)
        self.attempts = 0
        self.reset()
        return False

    def request(self, now, wanted_v, v_odom, w_odom, boost_v):
        """Вернуть скорость для команды: wanted_v или boost_v на время трогания."""
        still = abs(v_odom) < 0.02 and abs(w_odom) < 0.06
        if not self.enabled or boost_v is None or wanted_v < 0.05 or boost_v <= wanted_v:
            self.reset()
            return wanted_v
        if self.active_since is not None:
            if abs(v_odom) >= self.release_mps or now - self.active_since > self.max_s:
                if abs(v_odom) < self.release_mps:
                    self.cooldown_until = now + self.cooldown_s
                self.reset()
                return wanted_v
            return boost_v
        if not still:
            self.still_since = None
            return wanted_v
        if self.still_since is None:
            self.still_since = now
        if (self.attempts < self.limit and now - self.still_since >= self.detect_s
                and now >= self.cooldown_until):
            self.attempts += 1
            self.active_since = now
            self.count += 1
            return boost_v
        return wanted_v


def check_exit_lane(lane):
    """A narrow dark rim between two white areas is not the road (640x480)."""
    err, left, right, centres = lane
    if err is None or not centres:
        return
    lo = {y: x for x, y in left}
    hi = {y: x for x, y in right}
    # Only reject a fully bounded ribbon. A single visible edge is normal
    # in the left hairpin, as is a distant narrow row above a broad lane.
    ribbon = all(y in lo and y in hi and hi[y] - lo[y] < 100 for _, y in centres)
    require(not ribbon, "slalom exit rim")


class SlalomExit:
    """Prevent the return spline from turning across the outside of turn 3."""
    def __init__(self):
        self.last = None
        self.votes = 0
        self.confirmed = False

    @staticmethod
    def left_bend(frame, lane):
        err, left, right, _ = lane
        if err is None or err < .14 or left or len(right) < 3:
            return False
        # Follow the right boundary from near to far. The inside is broad
        # asphalt, with a bright white marking immediately to its right.
        hits = []
        for x, y in right:
            if not 165 <= x <= 625:
                continue
            white = frame[y, x+1:x+13].min(axis=1) >= 180
            road = frame[y, x-100:x-5, 2] < 158
            if white.sum() >= 3 and road.mean() > .85:
                hits.append((x, y))
        return (len(hits) >= 3 and hits[0][1] - hits[-1][1] >= 30
                and hits[0][0] - hits[-1][0] >= 110
                and all(x > nx for (x, _), (nx, _) in zip(hits, hits[1:])))

    def steer(self, frame, cfg, stamp, side, past_face, heading, rate, requested):
        if past_face < .035:
            return requested
        lane = detect_lane_road(frame, cfg, straight_mode=False)
        if past_face >= BOX_DEPTH:
            check_exit_lane(lane)
        if side != 1:
            return requested
        if self.last is None or stamp > self.last:
            if self.last is not None and stamp - self.last > .30:
                self.votes = 0
            self.last = stamp
            self.votes = self.votes + 1 if self.left_bend(frame, lane) else 0
            self.confirmed |= self.votes >= 2
        if not self.confirmed:
            return requested
        # Until the rear clears, allow only a shallow return to centre.
        # Compensate measured yaw rate instead of waiting for angular overshoot.
        target = -.10 * max(0., min(1., (BOX_DEPTH + .22 - past_face) / .16))
        limit = min(.30, cfg["slalom_max_turn"])
        guard = 2.0 * (target - heading) - .55 * rate
        return max(requested, min(limit, max(-limit, guard)))


def gate_approach_turn(requested, heading, rate, pts):
    """Limit left overshoot after the hairpin, with the gate in lidar range."""
    if requested <= 0. or not -.26 < heading < .41:
        return requested
    near = pts[(pts[:,0] >= .40) & (pts[:,0] < .95) & (np.abs(pts[:,1]) < .22)]
    if len(near) < 4:
        return requested
    # The chassis was still rotating left at +0.25 rad/s when the command
    # tapered off. Preserve all right corrections and never add a left turn.
    forecast = heading + .55 * max(0., rate)
    return min(requested, max(0., 1.5 * (.13 - forecast)))


class TrackMission:
    TIME_LIMIT_S = 240.

    def __init__(self, cfg, start):
        self.cfg, self.start = cfg, start
        require(type(cfg.get("skip_parking", False)) is bool, "invalid skip_parking")
        require(type(cfg.get("park_left_only", False)) is bool, "invalid park_left_only")
        self.stage = 'wait_green'
        self.sequence = None
        self.next_time = 0.
        self.bump_start = cfg["bumps_straight_start_m"]
        self.bump_end = cfg["bumps_straight_end_m"]
        self.bump_fast_at = self.bump_tick = None
        require(0.95 <= self.bump_start < self.bump_end <= 3.50, "invalid bump interval")
        require(0. < cfg["speed_bumps_straight"] <= .18, "invalid bump speed")
        require(.46 <= cfg["park_entry_dist"] <= .60 and
                cfg["park_entry_dist"] + .18 <= cfg["park_reverse_limit_m"] <= .85,
                "invalid parking depth")
        require(.01 <= cfg["park_coast_m"] <= .08, "parking geometry")
        require(2. <= cfg["park_pause_s"] <= 5., "invalid parking dwell")
        require(.10 <= cfg["post_park_curve_mps"] <= .12 and
                .10 <= cfg["post_park_straight_mps"] <= .17 and
                cfg["post_park_clear_m"] >= .80, "invalid return speed profile")
        require(.005 <= cfg["finish_clearance_m"] <= .020 and
                .055 <= cfg["finish_approach_mps"] <= .080 and
                130 <= cfg["finish_white_min"] <= 220 and
                .70 <= cfg["finish_fallback_east_m"] <= 1., "invalid finish distance")
        self.deadline = None
        self.exit_tracking = False
        self.exit_clear_frames = 0
        self.command = (0., 0.)
        self.stats = ""
        self.od = None
        self.mode = None
        self.last = {}
        # Диагностика: первичная причина остановки и состояние последнего шага.
        self.stop_info = None
        self.diag = {}
        self.launch = LaunchAssist(cfg)
        self.launch_stage = None
        self.blind_moving_s = 0.
        self.blind_path_m = 0.
        self._ds = self._dt = 0.
        self._v_odom = 0.
        require(0. < cfg.get("blind_stop_m", .24) <= .40 and
                2. <= cfg.get("blind_total_stop_s", 12.) <= 30., "invalid blind limits")
        require(.10 < cfg.get("launch_mps", .18) <= .18, "invalid launch speed")
        require(.150 <= cfg.get("slalom_clear_m", .171) <= .220, "invalid slalom clearance")
        require(0. <= cfg.get("slalom_hold_m", 0.) <= .12, "invalid slalom clearance")

    def _stop(self, code, **context):
        """Запомнить первичную причину. Стадия для пульта остаётся прежней."""
        if self.stop_info is None:
            if self.stage == 'PARK_SEARCH':
                context.setdefault('search', {k: v for k, v in self.diag.items() if k.startswith('park_')})
            self.stop_info = dict(code=code, text=STOP_TEXT.get(code, code), stage=self.stage,
                                  **context, **{k: self.diag.get(k) for k in
                                                ("el", "dist", "stage_s", "yaw_deg", "v_odom", "d_bump")})

    def step(self, frame, scan, travel, now, lane, steer, scan_yaw, *, raw_frame=None):
        require(frame.shape == (480,640,3) and self.od is not None, 'invalid inputs')
        # Keep the original and road view from this exact callback together.
        # Offline callers may supply only an unwarped camera image.
        self.raw_frame = frame if raw_frame is None else raw_frame
        require(self.raw_frame.shape == frame.shape, 'invalid inputs')
        require(abs(wrap(scan_yaw-math.pi)) < .001, 'scan mount')
        self.now = now
        self.lane_visible = lane is not None
        self.measured_speed = travel.speed
        self.last = {'/odom': (now,self.od), '/scan': (now,scan),
                     '/camera/image_raw': (now,frame)}
        if self.sequence is None:
            stage, _, _ = self.start.step(frame, 0., travel.speed, now)
            if stage != 'sprint':
                return (0.,0.)
            self.deadline = now + self.TIME_LIMIT_S
            self.sequence = self.plan()
        if self.stage in ('finished','mission_stop','time_limit','finish_unconfirmed'):
            return (0.,0.)
        if now >= self.deadline:
            self._stop("time_limit", last_stage=self.stage)
            self.stage = 'time_limit'
            self.command = (0., 0.)
            self.stats = ""
            return self.command
        if (now < self.next_time and self.stage in ('INNER_TO_GATE', 'TO_FINISH')
                and not self.lane_visible and self.command[0] > .10):
            self.command = (.10, self.command[1] * .10 / self.command[0])
        if now >= self.next_time:
            try:
                self.stage,v,w = next(self.sequence)
            except StopIteration:
                self._stop("mission_error", check='mission ended without finish')
                raise RuntimeError('mission ended without finish')
            except RuntimeError as exc:
                self._stop("mission_error", check=str(exc))
                raise
            try:
                require(math.isfinite(v) and math.isfinite(w), 'invalid velocity')
                if self.stage in ("SLALOM_BOXES", "SLALOM_INIT", "SLALOM_RECOVER"):
                    points = scan_points_robot(scan, self.cfg["laser_x_offset"])
                    require(len(points) > 0 and not construction_obstacle(points, v, w),
                            "slalom footprint blocked")
                    if self.stage == "SLALOM_BOXES":
                        require(not box_sweep_blocked(points, v, w), "slalom swept corner blocked")
            except RuntimeError as exc:
                self._stop("mission_error", check=str(exc))
                raise
            self.command = (v,w)
            self.next_time = now + .075
        return self.command

    def pause(self, seconds, label):
        deadline = self.now + 3.
        while self.mode != 4:
            require(self.now < deadline, 'Hold timeout')
            yield label,0.,0.
        end = self.now + seconds
        while self.now < end:
            require(self.mode == 4, 'Hold lost')
            yield label,0.,0.

    def stripe_target(self, seen):
        # The visual trigger moves with camera pitch. Bound it in odom space.
        lo, hi = self.start.zone_start_m, self.start.zone_end_m
        margin = min(self.cfg["stripe_stop_margin_m"], (hi-lo)/2) if seen is not None else min(.06, (hi-lo)/4)
        target = self.start.brake_at_m if seen is None else seen + self.cfg["stripes_roll_in_m"]
        return max(lo+margin, min(target, (lo+hi)/2))

    def exit_steering(self, bars, stable, error, yaw, gyro, speed, distance):
        # Transverse stripes corrupt the road-centre estimate. Hold the
        # approach heading until several consistent road observations.
        good = not bars and stable and error is not None and abs(error) <= 1.
        self.exit_clear_frames = self.exit_clear_frames + 1 if good else 0
        if self.exit_clear_frames >= 3:
            self.exit_tracking = True
        if not self.exit_tracking:
            require(distance < self.cfg["exit_unconfirmed_m"], "unconfirmed lane after stripes")
            target = -self.cfg["k_yaw_straight"] * yaw
        else:
            target = self.cfg["kp_curve"] * error
        # Bound curvature by measured forward speed, even when wheels stall.
        limit = min(self.cfg["max_turn"], self.cfg["exit_curvature_max"] * max(0., speed))
        return max(-limit, min(limit, target - self.cfg["kd_gyro"] * gyro))

    def stripe_pause(self):
        deadline = self.now + 3.
        while self.mode != 4 or abs(self.measured_speed) > .02:
            require(self.now < deadline, 'stripe Hold timeout')
            yield '5 полос', 0., 0.
        stopped_at = self.now
        end = stopped_at + self.cfg['stripes_pause_s']
        good = 0
        while True:
            require(self.mode == 4 and abs(self.measured_speed) <= .02, 'stripe Hold lost')
            good = good + 1 if self.lane_visible else 0
            if self.now >= end and good >= 3:
                return stopped_at
            if self.now >= end + 2.:
                raise RuntimeError('lane missing after stripes')
            yield '5 полос', 0., 0.

    def _smooth_err(self, err_raw, err_f):
        if err_f is None:
            return err_raw
        max_jump = float(self.cfg.get("err_max_jump", 0.35))
        delta = max(-max_jump, min(max_jump, err_raw - err_f))
        clamped = err_f + delta
        alpha = self.cfg["err_alpha"]
        return alpha * clamped + (1.0 - alpha) * err_f

    def right_edge_turn(self, turn, distance, lateral, heading, rows):
        """Blend the right-edge centre estimate with the slalom odometry on exit."""
        # Positive is left. Do not force a left turn merely because the left
        # edge fell out of view. Release the odometry bias in the hairpin.
        blend = max(0., 1. - distance / .30) * max(0., 1. - abs(heading) / .26)
        if rows >= 2:
            blend *= .55 * max(0., 1. - abs(turn) / .22)
        centre = max(-.12, min(.12, -1.2 * lateral - .8 * heading))
        return (1. - blend) * turn + blend * centre

    def bump_pair(self, frame, distance, yaw):
        """Alternate evidence on the straight only. Never infer a missing edge."""
        if (not self.exit_tracking or not self.bump_start <= distance <= min(2.8, self.bump_end)
                or abs(wrap(yaw - math.pi/2)) > .25 or frame is None):
            return None
        pair = _straight_tapes(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), frame[:, :, 2],
                               self.cfg['target_x'], self.cfg['road_red_max'])
        if (pair is not None and abs(pair[0]) <= .22 and len(pair[3]) >= 5
                and pair[3][-1][1]-pair[3][0][1] >= 15):
            return pair
        return None

    def bump_heading(self, distance, yaw, gyro, turn, reliable):
        """End the first left turn before the straight, including yaw lag."""
        if not self.bump_start <= distance <= min(2.80, self.bump_end):
            return turn
        error = wrap(yaw - math.pi/2)
        require(error < math.radians(30.), "excess rotation before bumps")
        if error < -math.radians(20.):
            return turn
        # Bound camera steering by the predicted heading. Keep the tighter
        # cone while the image estimates disagree. Never accelerate here.
        predicted = error + .38 * gyro
        band = math.radians(7. if reliable else 3.)
        lo = -1.7 * (band + predicted)
        hi = 1.7 * (band - predicted)
        limit = self.cfg["max_turn"]
        return max(-limit, min(limit, max(lo, min(hi, turn))))

    def bump_speed_allowed(self, distance, yaw, stable, error, filtered, turn, points):
        # A clear lane requires actual forward returns, not an empty scan.
        if not (self.bump_start <= distance <= self.bump_end and self.lane_visible
                and stable and error is not None and abs(error) < .18
                and abs(filtered) < .18 and abs(turn) <= .18
                and abs(wrap(yaw - math.pi / 2)) < .24):
            return False
        return self.bump_clear(points)

    def bump_clear(self, points):
        forward = points[(points[:, 0] > .06)
                         & (np.abs(points[:, 1]) <= self.cfg["bumper_half_y"]), 0]
        return forward.size >= 2 and float(forward.min()) >= .45

    def first_bump_speed(self, now, distance, frame, points, yaw, gyro, speed, turn,
                          stable, error, filtered):
        """Bridge a short pitch-induced disagreement on the first ridge only."""
        previous, self.bump_tick = self.bump_tick, now
        fast = self.cfg["speed_bumps_straight"]
        if (not self.exit_tracking or not 1.35 <= distance <= 1.95
                or not self.bump_start <= distance <= self.bump_end
                or not self.lane_visible or not stable or error is None or filtered is None
                or not (abs(error) < .24 and abs(filtered) < .24 and abs(turn) <= .18
                        and abs(gyro) <= .23 and abs(wrap(yaw-math.pi/2)) <= .11)):
            self.bump_fast_at = None
            return speed
        if speed == fast:
            # Only a normal, fully qualified fast command can start the hold.
            self.bump_fast_at = (now, distance)
            return speed
        if self.bump_fast_at is None:
            return speed
        start, origin = self.bump_fast_at
        if (previous is not None and 0 < now-previous <= .25
                and 0 < now-start <= 1.30 and 0 <= distance-origin <= .26):
            # Require both painted edges on the CURRENT frame, independent of
            # the dark road estimate. Keep the heading limiter's steering.
            pair = self.bump_pair(frame, distance, yaw)
            if (pair is not None and abs(pair[0]) < .18 and abs(pair[0]-error) <= .12
                    and self.bump_clear(points)):
                self.diag["bump_hold"] = True
                self.diag["bump_pair_error"] = round(pair[0], 3)
                return fast
        self.bump_fast_at = None
        return speed

    def parking_clearance(self, parking, east, heading, depth, stopping):
        """Проверить габарит и глубину по разметке и одометрии."""
        side = parking.side_margin(east, heading)
        # Минимальная глубина не заменяет проверку положения в синей зоне.
        depth_min = self.cfg["park_entry_dist"] - .03
        measured = dict(park_target_m=round(parking.target, 3),
                        park_offset_m=round(east - parking.target, 3),
                        park_depth_m=round(depth, 3), park_min_m=round(depth_min, 3),
                        park_margin_m=round(side, 3))
        self.diag.update(measured)
        if not math.isfinite(side) or side < .025:
            self._stop("park_side_margin", **measured)
            return False
        if stopping and (not math.isfinite(depth) or depth < depth_min):
            self._stop("park_incomplete", **measured)
            return False
        if stopping:
            require(parking.entrance is not None and parking.back is not None,
                    "parking paint lost")
            tail, wheel, nose = parking.longitudinal(depth, heading)
            offset = east - parking.target - .0915*math.cos(heading)
            depth_error = depth - .0915*math.sin(heading) - .5*(parking.entrance + parking.back)
            measured.update(park_depth_error_m=round(depth_error, 3), park_rear_m=round(tail,3), park_wheel_m=round(wheel,3),
                            park_nose_m=round(nose,3), park_centre_error_m=round(offset,3))
            self.diag.update(measured)
            require(tail >= .025 and wheel >= .055 and nose >= .025, "parking outside paint")
            require(abs(offset) <= .060, "parking not centred")
            if self.stage == "Парковка":
                require(abs(depth_error) <= .060, "parking not centred")
        return True

    def parking_hold(self):
        # Do not count coasting into the bay toward the stationary dwell.
        deadline = self.now + 3.
        while self.mode != 4 or abs(self.measured_speed) > .02:
            require(self.now < deadline, "parking Hold timeout")
            yield "Парковка", 0., 0.
        end = self.now + self.cfg["park_pause_s"]
        while self.now < end:
            require(self.mode == 4 and abs(self.measured_speed) <= .02, "parking Hold lost")
            yield "Парковка", 0., 0.

    def return_speed(self, stage, distance, yaw, v, w, gyro, error, points):
        """Retain the requested curvature. Stay slow near the gate and on tight turns."""
        if (not self.lane_visible or error is None or abs(error) > .32
                or not .086 <= v <= .10 or abs(gyro) > .32
                or not .035 <= self.measured_speed <= .20
                or stage not in ("INNER_TO_GATE", "TO_FINISH")
                or (stage == "TO_FINISH" and distance < .65)):
            return v, w
        corridor = points[(points[:, 0] > .06) & (np.abs(points[:, 1]) < .16), 0]
        if len(corridor) < 2 or corridor.min() < self.cfg["post_park_clear_m"]:
            return v, w
        heading = min(abs(wrap(yaw)), abs(wrap(yaw - math.pi)))
        if abs(w) <= .105 and abs(gyro) <= .16 and abs(error) < .16 and heading <= .26:
            target = self.cfg["post_park_straight_mps"]
        elif stage == "INNER_TO_GATE" and abs(w) <= .22:
            target = self.cfg["post_park_curve_mps"]
        else:
            return v, w
        turn = w * target / v
        if abs(turn) > .29:
            return v, w
        return target, turn

    def compute_curve_speed(self, err_abs):
        cfg = self.cfg
        if err_abs <= 0.16:
            return cfg["speed_straight"]
        if err_abs <= 0.45:
            u = (err_abs - 0.16) / (0.45 - 0.16)
            return cfg["speed_straight"] + u * (cfg["speed_turn_mid"] - cfg["speed_straight"])
        if err_abs <= 0.78:
            return cfg["speed_turn_sharp"]
        return cfg["speed_turn_pivot"]

    def _handle_blind(self, now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump):
        """Камера не дала оценку полосы. Короткий проезд по курсу, затем остановка.

        Предел задаётся временем ДВИЖЕНИЯ и путём. Пока робот стоит после паузы
        (привод ещё не тронулся), таймер не идёт: иначе 2,2 с истекают раньше, чем
        робот сдвинется, и заезд кончается на месте. Так выглядела остановка 26 декабря
        в 17:44 (журнал миссии того заезда не сохранился, это наиболее вероятная ветвь).
        """
        if blind_since is None:
            blind_since = now_t
            blind_yaw = yaw_rel
            self.blind_moving_s = 0.
            self.blind_path_m = 0.
        if abs(self._v_odom) > .02:
            self.blind_moving_s += self._dt
        self.blind_path_m += self._ds
        blind_dt = now_t - blind_since
        self.diag.update(blind_dt=round(blind_dt, 2), blind_moving_s=round(self.blind_moving_s, 2),
                         blind_path_m=round(self.blind_path_m, 3))
        limit_s, limit_m = self.cfg["blind_stop_s"], self.cfg.get("blind_stop_m", .24)
        leaving_stripes = self.stage == "BUMPS_ZIGZAG" and not self.exit_tracking
        if leaving_stripes:
            # Выезд с полос: прямой участок 0,48 м уже ограничен exit_unconfirmed_m.
            limit_s = self.cfg.get("blind_exit_stop_s", 4.5)
            limit_m = min(self.cfg.get("blind_exit_stop_m", .40), self.cfg["exit_unconfirmed_m"] - .06)
        if (self.blind_moving_s > limit_s or self.blind_path_m > limit_m
                or blind_dt > self.cfg.get("blind_total_stop_s", 12.)):
            print(f"[{el:.1f}s] СТОП: разметка потеряна на {blind_dt:.1f} с "
                  f"(в движении {self.blind_moving_s:.1f} с, путь {self.blind_path_m:.2f} м)", flush=True)
            self._stop("vision_timeout", blind_s=round(blind_dt, 2),
                       moving_s=round(self.blind_moving_s, 2), path_m=round(self.blind_path_m, 3),
                       limit_s=limit_s, limit_m=round(limit_m, 2))
            return 0.0, 0.0, err_f, blind_since, blind_yaw, True
        if leaving_stripes or self.blind_moving_s <= self.cfg["blind_straight_s"]:
            w_cmd = max(-0.18, min(0.18, -1.1 * wrap(yaw_rel - blind_yaw)))
            v_cmd = self.cfg["speed_straight"]
            return v_cmd, w_cmd, err_f, blind_since, blind_yaw, False
        err_f = 0.0 if err_f is None else (err_f * 0.85)
        w_cmd = max(-self.cfg["max_turn"], min(self.cfg["max_turn"], self.cfg["kp_curve"] * err_f))
        v_cmd = self.cfg["speed_turn_mid"]
        return v_cmd, w_cmd, err_f, blind_since, blind_yaw, False


    def plan(self):
        clock = lambda: self.now
        args = SimpleNamespace(start_stage='sprint', stop_after=None, max_time=self.TIME_LIMIT_S)
        odom0 = self.last["/odom"][1]
        prev_x, prev_y = odom0.pose.pose.position.x, odom0.pose.pose.position.y
        yaw0 = yaw_from_odom(odom0)
        start_x, start_y = prev_x, prev_y
        # If starting directly at a westbound stage (slalom/to_parking/gate), shift yaw0 by pi so east=0, west=pi
        if args.start_stage in ("slalom", "to_parking", "gate"):
            yaw0 = wrap(yaw0 - math.pi)

        stage_map = {
            "sprint": "SPRINT_STRIPES",
            "bumps": "BUMPS_ZIGZAG",
            "slalom": "SLALOM_INIT",
            "to_parking": "TO_PARKING",
            "parking": "PARK_SEARCH",
            "gate": "INNER_TO_GATE",
            "finish": "TO_FINISH",
        }
        stage = stage_map[args.start_stage]
        first_box = FirstBoxApproach()

        dist = 0.0
        stage_s = 0.0
        err_f = 0.0
        stripes_seen_dist = None
        candidate = None
        sprint_gate1_t = None
        previous_axle, previous_t = 0., clock()
        blind_since = None
        blind_yaw = None

        progress_mark = None
        # Anti-stall tracker
        stall_since = None
        boost_until = -1.0

        # Slalom state
        exit_guard = SlalomExit()
        narrow_until = -math.inf
        slalom_origin = None  # (ox, oy, yaw_west)
        slalom_u_b1 = 0.65
        slalom_s1 = 1  # +1 pass left, -1 pass right
        slalom_v_ref = 0.0
        progress = SlalomProgress()
        path_mode = bool(self.cfg.get("slalom_path", True))
        tracker = path = None
        pair_votes = []          # ранний выбор стороны по паре блоков
        pair_scan = None
        entry_align_start = None
        slalom_recoveries = 0
        slalom_rec_phase = None  # "back" or "turn"
        slalom_rec_s = 0.0
        slalom_rec_dir = 1.0     # +1 left, -1 right
        slalom_rec_t0 = 0.0

        # Parking state
        parking = ParkingTarget(self.cfg) if stage == "PARK_SEARCH" else None
        passing_bays = False
        park_origin = 0.
        park_drive_s = 0.0
        park_lane = park_entry = 0.
        park_return = 0.
        park_exit_u_east = 0.90

        # Gate / Finish state
        gate_seen_east_to_west = (args.start_stage == "gate")
        gate_pass_yaw = math.pi
        finish = FinishCrossing()
        finish_origin = None
        finish_aligned = False

        t0 = clock()
        loop_t = t0
        step = 0
        yaw_deg = 0.0

        bgr0 = self.last["/camera/image_raw"][1]
        e0, pl0, pr0, pc0 = detect_lane_road(bgr0, self.cfg, straight_mode=(stage == "SPRINT_STRIPES"))

        while clock() - t0 < args.max_time:
            self.stage = stage
            now_t = clock()
            el = now_t - t0
            _, im = self.last["/camera/image_raw"]

            _, sc = self.last["/scan"]


            od = self.last["/odom"][1]
            px, py = od.pose.pose.position.x, od.pose.pose.position.y
            ds = math.hypot(px - prev_x, py - prev_y)
            dist += ds
            stage_s += ds
            prev_x, prev_y = px, py
            yaw_rel = wrap(yaw_from_odom(od) - yaw0)
            yaw_deg = math.degrees(yaw_rel)
            v_odom = od.twist.twist.linear.x
            w_odom = od.twist.twist.angular.z

            pts = scan_points_robot(sc, self.cfg["laser_x_offset"])
            bgr = im
            self._dt = max(0., min(.5, now_t - loop_t))
            loop_t = now_t
            self._ds, self._v_odom = ds, v_odom
            self.diag = dict(el=round(el, 2), stage=stage, dist=round(dist, 3), stage_s=round(stage_s, 3),
                             yaw_deg=round(yaw_deg, 1), v_odom=round(v_odom, 3), w_odom=round(w_odom, 3))

            correcting = False
            # Stage-appropriate emergency front bumper (disabled during reverse!)
            if stage in ("PARK_REVERSE", "SLALOM_RECOVER"):
                d_bump = float("inf")
                bump_lim = 0.0
            elif stage == "SLALOM_BOXES":
                d_bump, _ = corridor_distance(
                    pts, self.cfg["slalom_bumper_half_y"], min_points=3, x_min=0.05, x_max=2.0
                )
                bump_lim = self.cfg["slalom_bumper_m"]
            elif stage == "TO_FINISH" and stage_s < 2.00:
                # Narrow bumper while passing between the barrier gate posts & traffic-light stand (40 cm lane)
                d_bump, _ = corridor_distance(
                    pts, 0.070, min_points=3, x_min=0.05, x_max=2.0
                )
                bump_lim = 0.11
            elif stage == "PARK_DRIVE_IN":
                d_bump, _ = corridor_distance(
                    pts, self.cfg["bumper_half_y"], min_points=3, x_min=0.06, x_max=2.0
                )
                bump_lim = 0.14  # soft park_front_stop_m handles normal stop cleanly
            else:
                d_bump, _ = corridor_distance(
                    pts, self.cfg["bumper_half_y"], min_points=2, x_min=0.06, x_max=2.5
                )
                bump_lim = self.cfg["bumper_stop_m"]

            self.diag["d_bump"] = None if math.isinf(d_bump) else round(d_bump, 3)
            if stage not in ("PARK_REVERSE", "SLALOM_RECOVER") and d_bump < bump_lim:
                print(f"[{el:.1f}s] ЭКСТРЕННЫЙ СТОП ({stage}): препятствие {d_bump:.2f} м!", flush=True)
                self._stop("front_corridor", distance_m=round(d_bump, 3), limit_m=bump_lim)
                break

            err_raw = None
            pl, pr, pc = [], [], []
            v_cmd, w_cmd = 0.0, 0.0
            note = ""
            return_error = None
            # Lateral coordinate in the original track frame, along the parking bay.
            park_east = (px-start_x)*math.cos(yaw0) + (py-start_y)*math.sin(yaw0) - park_origin
            north = (py - start_y) * math.cos(yaw0) - (px - start_x) * math.sin(yaw0)

            # ================================================================
            # STAGE 2: SPRINT_STRIPES (faster straight + 10cm extra roll-in + 1s pause)
            # ================================================================
            if stage == "SPRINT_STRIPES":
                # Forward projection of the drive axle, not accumulated lateral jitter.
                dist = ((px - start_x) * math.cos(yaw0) + (py - start_y) * math.sin(yaw0))
                lateral = -(px - start_x) * math.sin(yaw0) + (py - start_y) * math.cos(yaw0)
                if sprint_gate1_t is None and dist >= 0.16:
                    fraction = (.16 - previous_axle) / (dist - previous_axle)
                    sprint_gate1_t = previous_t + fraction * (now_t - previous_t)
                previous_axle, previous_t = dist, now_t
                hit_s, sfrac, _ = detect_stripes(bgr, self.cfg)
                err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=True)
                note = f"strp={sfrac:.2f}"

                eligible = hit_s and dist >= self.cfg["stripes_min_dist_m"]
                if not eligible:
                    candidate = None
                if stripes_seen_dist is None and eligible:
                    if candidate is not None and 0 < now_t-candidate[0] <= .30:
                        stripes_seen_dist = candidate[1]
                    else:
                        candidate = (now_t, dist)
                if stripes_seen_dist is not None and candidate is not None:
                    candidate = None
                    print(
                        f"[{el:.1f}s] Подтверждена тормозная зона (d={dist:.2f}m, frac={sfrac:.3f}) -> "
                        f"цель {self.stripe_target(stripes_seen_dist):.2f}m",
                        flush=True,
                    )
                if dist >= self.stripe_target(stripes_seen_dist) - 1e-6:
                    why = f"roll={dist - stripes_seen_dist:.2f}m" if stripes_seen_dist is not None else "fallback"
                    self.stats = f"stop_request={dist:.3f} target={self.stripe_target(stripes_seen_dist):.3f} {why}"
                    stopped_at = yield from self.stripe_pause()
                    sprint_dt = stopped_at - sprint_gate1_t
                    settled = self.last["/odom"][1].pose.pose.position
                    axle = (settled.x - start_x) * math.cos(yaw0) + (settled.y - start_y) * math.sin(yaw0)
                    self.stats = f"settled_axle={axle:.3f} gate_to_hold_s={sprint_dt:.2f}"
                    print(self.stats, flush=True)
                    require(self.start.zone_start_m <= axle <= self.start.zone_end_m,
                            "axle outside stop zone")
                    if args.stop_after == "stripes":
                        break
                    stage = "BUMPS_ZIGZAG"
                    stage_s = 0.0
                    err_f = None
                    stall_since = None
                    od_r = self.last["/odom"][1]
                    prev_x, prev_y = od_r.pose.pose.position.x, od_r.pose.pose.position.y
                    print(f"[{clock() - t0:.1f}s] СТАРТ ЭТАПА BUMPS_ZIGZAG!", flush=True)
                    continue

                # Keep the approach margin for the runtime slew limit and sensor latency.
                clear = sprint_clear(pts, self.cfg["laser_x_offset"])
                aligned = abs(yaw_rel) < .14 and abs(lateral) < .09
                if not clear or not aligned or err_raw is None or abs(err_raw) > .25:
                    v_cmd = self.cfg["speed_straight"]
                elif candidate is not None or stripes_seen_dist is not None or dist >= self.start.zone_start_m - .34:
                    v_cmd = self.cfg["speed_straight"]
                else:
                    v_cmd = self.cfg["speed_sprint"]

                vis_term = 0.0
                if dist >= 0.25 and sfrac < 0.02 and err_raw is not None:
                    err_f = 0.5 * err_raw + 0.5 * (0.0 if err_f is None else err_f)
                    clamped = max(-self.cfg["vis_clamp_straight"], min(self.cfg["vis_clamp_straight"], err_f))
                    vis_term = self.cfg["k_vis_straight"] * clamped
                w_cmd = -self.cfg["k_yaw_straight"] * yaw_rel + vis_term
                w_cmd = max(-self.cfg["max_turn_straight"], min(self.cfg["max_turn_straight"], w_cmd))

            # ================================================================
            # STAGE 3: BUMPS_ZIGZAG (Turn 1 -> 2 bumps -> Turn 2 -> 50cm Zig-Zag -> Box 1)
            # ================================================================
            elif stage == "BUMPS_ZIGZAG":
                bars, sfrac, _ = detect_stripes(bgr, self.cfg)
                heading = wrap(yaw_rel - math.pi)
                westbound = abs(heading) < self.cfg["boxes_yaw_tol_rad"]
                # Ранний вход на стройку. Блоки 1 и 2 всегда стоят по разные стороны, поэтому
                # сторону первого видно по паре ещё на выходе из зигзага, за 0,5–1,0 м.
                # Три разных скана подряд должны дать одну и ту же сторону.
                if (path_mode and stage_s >= self.cfg["boxes_min_s_after_m"]
                        and abs(heading) <= self.cfg.get("slalom_early_heading_rad", .55)
                        and sc is not pair_scan):
                    pair_scan = sc
                    seen = find_boxes(lane_points(pts, 0., 0., heading), 0., 0.,
                                      half_window=.62, ahead=1.55, behind=-.25)
                    side = pair_side(seen)
                    if (side is not None and (
                            self.cfg.get("slalom_early_min_m", .45) <= seen[0][0]
                            <= self.cfg.get("slalom_early_max_m", .95)
                            or close_pair(seen, side, heading))):
                        # On a late entry avoid voting three times for a frozen scan
                        # or combining two unrelated detections.
                        stamp = getattr(getattr(sc, "header", None), "stamp", None)
                        key = None if stamp is None else (stamp.sec, stamp.nanosec)
                        if pair_votes:
                            _, prev_t, prev_x, prev_key = pair_votes[-1]
                            if (abs(prev_x - seen[0][0]) > .085 or now_t <= prev_t
                                    or (key is not None and prev_key is not None and key <= prev_key)):
                                pair_votes = []
                        pair_votes = (pair_votes + [(side, now_t, seen[0][0], key)])[-3:]
                    else:
                        pair_votes = []
                    if (len(pair_votes) == 3 and len({v[0] for v in pair_votes}) == 1
                            and pair_votes[-1][1] - pair_votes[0][1] <= .45):
                        first, second = seen[0], seen[1]
                        slalom_s1 = side
                        slalom_origin = (px, py, wrap(yaw0 + math.pi))
                        slalom_u_b1 = max(0.36, first[0] + 0.04)
                        tracker = BoxTracker(slalom_s1, self.cfg["slalom_box_spacing"])
                        tracker.seed(0, first[0], first[2] if side > 0 else first[1])
                        tracker.seed(1, second[0], second[1] if side > 0 else second[2])
                        path = SlalomPath(tracker, 0., 0., self.cfg.get("slalom_clear_m", .171),
                                          hold_m=self.cfg.get("slalom_hold_m", 0.))
                        progress = SlalomProgress()
                        print(f"[{el:.1f}s] СТРОЙКА ПО ПАРЕ БЛОКОВ: 1-й в {first[0]:.2f} м "
                              f"{'СПРАВА' if side > 0 else 'СЛЕВА'}, 2-й в {second[0]:.2f} м, курс "
                              f"{math.degrees(heading):+.0f}° -> ОБЪЕЗД {'СЛЕВА' if side > 0 else 'СПРАВА'}", flush=True)
                        stage = "SLALOM_BOXES"
                        stage_s = 0.0
                        stall_since = None
                        continue
                early = first_box.ready(sc, now_t, pts, heading, err_f,
                    self.lane_visible and stage_s >= self.cfg["boxes_min_s_after_m"])
                if stage_s >= self.cfg["boxes_min_s_after_m"] and (westbound or early) and abs(err_f or 0.0) < 0.25:
                    box1 = detect_nearest_box_cluster(
                        pts, x_min=0.14, x_max=self.cfg["boxes_detect_m"],
                        half_y=self.cfg["boxes_half_y"], min_points=4,
                    )
                    if box1 is not None and not westbound:
                        bx, by, count = box1
                        if count < 10 or (bx * math.sin(heading) + by * math.cos(heading)) * heading <= 0:
                            box1 = None
                    if box1 is not None:
                        bx, by, bcnt = box1
                        # Rotate box1 vector into the true westbound lane axis so any residual yaw angle can't flip left/right!
                        dyaw = wrap(yaw_rel - math.pi)
                        bx_lane = bx * math.cos(dyaw) - by * math.sin(dyaw)
                        by_lane = bx * math.sin(dyaw) + by * math.cos(dyaw)
                        side_str = "СПРАВА" if by_lane < 0 else "СЛЕВА"
                        pass_str = "СЛЕВА" if by_lane < 0 else "СПРАВА"
                        print(
                            f"[{el:.1f}s] ОБНАРУЖЕНА 1-Я КОРОБКА СТРОЙКИ: x={bx_lane:.2f}m y={by_lane:+.2f}m ({bcnt}т, {side_str}) "
                            f"-> ОБХОД {pass_str}!",
                            flush=True,
                        )
                        if args.stop_after == "boxes_detect":
                            break
                        # Initialize slalom frame aligned with westbound lane
                        yaw_west = wrap(yaw0 + math.pi)
                        slalom_origin = (px, py, yaw_west)
                        slalom_u_b1 = max(0.36, bx_lane + 0.04)
                        slalom_s1 = 1 if by_lane < 0.0 else -1
                        slalom_v_ref = slalom_s1 * self.cfg["slalom_lat_amp"]
                        progress = SlalomProgress()
                        if path_mode:
                            # Поздний вход: виден только первый блок. Его внутренний край берём
                            # из группы точек, ось полосы считаем проходящей через робот.
                            seen = find_boxes(lane_points(pts, 0., 0., dyaw), 0., 0., half_window=.40, ahead=1.2)
                            near = min(seen, key=lambda b: abs(b[0] - bx_lane)) if seen else None
                            if near is not None and abs(near[0] - bx_lane) <= .12:
                                edge = near[2] if slalom_s1 > 0 else near[1]
                            else:
                                edge = by_lane + slalom_s1 * .09
                            tracker = BoxTracker(slalom_s1, self.cfg["slalom_box_spacing"])
                            tracker.seed(0, bx_lane, edge)
                            path = SlalomPath(tracker, 0., 0., self.cfg.get("slalom_clear_m", .171),
                                          hold_m=self.cfg.get("slalom_hold_m", 0.))
                        stage = "SLALOM_BOXES"
                        stage_s = 0.0
                        stall_since = None
                        continue

                l_scale = 0.82 if stage_s >= 2.8 else 1.0
                (err_raw, pl, pr, pc), stable_curve = curve_consensus(bgr, self.cfg, l_scale)
                if err_raw is None or abs(err_raw) > 1.:
                    pair = self.bump_pair(bgr, stage_s, yaw_rel)
                    if pair is not None:
                        err_raw, pl, pr, pc = pair
                        stable_curve = False  # paired fallback never permits boost
                if not self.exit_tracking:
                    require(stage_s < self.cfg["exit_unconfirmed_m"], "unconfirmed lane after stripes")
                    if err_raw is None:
                        self.exit_clear_frames = 0
                if err_raw is None:
                    v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                        now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                    )
                    if stop_blind:
                        break
                elif not self.exit_tracking or (stage_s < 1.2 and abs(yaw_deg) < 70.):
                    blind_since = blind_yaw = None
                    if not self.exit_tracking:
                        err_f = None
                    err_f = self._smooth_err(err_raw, err_f)
                    w_cmd = self.exit_steering(bars, stable_curve, err_f, yaw_rel, w_odom, v_odom, stage_s)
                    v_cmd = self.cfg["speed_straight"]
                else:
                    blind_since = None
                    blind_yaw = None
                    err_f = self._smooth_err(err_raw, err_f)
                    w_cmd = self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom
                    w_cmd = max(-self.cfg["max_turn"], min(self.cfg["max_turn"], w_cmd))
                    if self.bump_speed_allowed(stage_s, yaw_rel, stable_curve, err_raw,
                                               err_f, w_cmd, pts):
                        v_cmd = self.cfg["speed_bumps_straight"]
                    else:
                        v_cmd = self.compute_curve_speed(abs(err_f))

                if self.exit_tracking:
                    bounded = self.bump_heading(stage_s, yaw_rel, w_odom, w_cmd,
                        self.lane_visible and stable_curve and err_raw is not None)
                    if bounded != w_cmd:
                        v_cmd = min(v_cmd, self.cfg["speed_straight"])
                        w_cmd = bounded
                        if err_f is not None:
                            err_f = max(-.18, min(.18, err_f))
                    v_cmd = self.first_bump_speed(now_t, stage_s, bgr, pts, yaw_rel, w_odom,
                                                  v_cmd, w_cmd, stable_curve, err_raw, err_f)

            # ================================================================
            # STAGE 4: SLALOM_BOXES (3 alternating construction boxes)
            # ================================================================
            elif stage == "SLALOM_INIT":
                box1 = detect_nearest_box_cluster(
                    pts, x_min=0.14, x_max=1.10, half_y=self.cfg["boxes_half_y"], min_points=4
                )
                if box1 is not None:
                    bx, by, bcnt = box1
                    yaw_west = wrap(yaw0 + math.pi)
                    slalom_origin = (px, py, yaw_west)
                    slalom_u_b1 = max(0.36, bx + 0.04)
                    slalom_s1 = 1 if by < 0.0 else -1
                    slalom_v_ref = slalom_s1 * self.cfg["slalom_lat_amp"]
                    progress = SlalomProgress()
                    slalom_recoveries = 0
                    tracker = path = None
                    print(f"[{el:.1f}s] SLALOM_INIT: box1 x={bx:.2f} y={by:+.2f} s1={slalom_s1:+d}", flush=True)
                    stage = "SLALOM_BOXES"
                    stage_s = 0.0
                    continue
                v_cmd = self.cfg["slalom_speed"]
                w_cmd = max(-0.20, min(0.20, -1.2 * wrap(yaw_rel - math.pi)))

            elif stage == "SLALOM_RECOVER":
                # Short backup + pivot toward free gap instead of aborting the whole run
                if slalom_rec_phase == "back":
                    slalom_rec_s += ds
                    if slalom_rec_s >= self.cfg["slalom_recover_back_m"] or (now_t - slalom_rec_t0) >= 2.2:
                        slalom_rec_phase = "turn"
                        slalom_rec_t0 = now_t
                        print(f"[{el:.1f}s] SLALOM_RECOVER: откат {slalom_rec_s:.2f}м готов -> доворот {'ВЛЕВО' if slalom_rec_dir > 0 else 'ВПРАВО'}!", flush=True)
                    v_cmd = -0.115
                    w_cmd = 0.0
                    note = f"rec_back={slalom_rec_s:.2f}"
                else:
                    if (now_t - slalom_rec_t0) >= 0.85:
                        print(f"[{el:.1f}s] SLALOM_RECOVER: доворот готов -> возврат в SLALOM_BOXES!", flush=True)
                        stage = "SLALOM_BOXES"
                        continue
                    v_cmd = 0.078
                    w_cmd = 0.35 * slalom_rec_dir
                    note = f"rec_turn={'L' if slalom_rec_dir > 0 else 'R'}"

            elif stage == "SLALOM_BOXES" and path is not None:
                # Траектория между блоками по измерениям лидара (slalom.py).
                ox, oy, yaw_west = slalom_origin
                cw, sw = math.cos(yaw_west), math.sin(yaw_west)
                u = cw * (px - ox) + sw * (py - oy)
                v_lat = -sw * (px - ox) + cw * (py - oy)
                dyaw_w = wrap(yaw_from_odom(od) - yaw_west)
                tracker.update(sc, lane_points(pts, u, v_lat, dyaw_w), u)
                third = tracker.face_u(2)
                for k in (0, 1):
                    if tracker.too_tight(k):
                        self._stop("slalom_too_tight", box=k+2,
                                   spacing_m=round(tracker.measured_step(k), 3))
                        yield "mission_stop", 0., 0.
                        return
                seen = [tracker.known(k) for k in range(3)]
                if (third is not None and seen[0] and seen[2] and abs(dyaw_w) <= .22
                        and u >= third + BOX_DEPTH + self.cfg.get("slalom_exit_after_m", .32)):
                    print(f"[{el:.1f}s] СТРОЙКА (3 КОРОБКИ) ПРОЙДЕНА! u={u:.2f}m lat={v_lat:+.2f}m "
                          f"шаг={tracker.step():.2f}m -> TO_PARKING", flush=True)
                    if args.stop_after == "slalom":
                        break
                    stage = "TO_PARKING"
                    stage_s = 0.0
                    err_f = None
                    blind_since = None
                    stall_since = None
                    continue
                # 26.12 шаг блоков был 0,47 и 0,67 м: прежний предел 1,45 м от первого блока
                # заканчивался за 4 см до подтверждения выхода. Здесь предел от третьего блока.
                require(u <= (third if third is not None else slalom_u_b1 + 1.2) + BOX_DEPTH + 1.0,
                        "unconfirmed slalom exit")
                lat_ref = path.reference(u)[0]
                if d_bump <= self.cfg["slalom_recover_m"] and slalom_recoveries < self.cfg["slalom_recover_max"]:
                    slalom_recoveries += 1
                    slalom_rec_phase = "back"
                    slalom_rec_s = 0.0
                    slalom_rec_t0 = now_t
                    slalom_rec_dir = 1.0 if lat_ref >= v_lat else -1.0
                    print(f"[{el:.1f}s] SLALOM_RECOVER #{slalom_recoveries}: близко к коробке ({d_bump:.2f}м)", flush=True)
                    stage = "SLALOM_RECOVER"
                    continue
                v_cmd = self.cfg["slalom_speed"]
                # Reduce speed only around a measured tight transition. Latch the
                # far end so a noisy edge cannot toggle the command every scan.
                for k in (0, 1):
                    gap = tracker.passage(k)
                    if gap is None:
                        continue
                    back, b, opening, middle = gap
                    a = back - BOX_DEPTH
                    if a - (.37 if opening < .18 else .23) <= u <= b + .14:
                        self.diag.update(gap_pair=k+1, gap_along=round(b-back, 3),
                                         gap_lateral=round(opening, 3),
                                         gap_mid=[round((b+back)*.5, 3), round(middle, 3)],
                                         gap_preview=round(path.passage_preview(u), 3))
                        # Even a long step can require a sharp lateral switch.
                        if b-a < .43 or opening < .18:
                            narrow_until = max(narrow_until, b + .14)
                # Entering from the wrong side, still facing the first block.
                if (seen[0] and u < .12 and tracker.face_u(0) < .68
                        and tracker.sign[0] * dyaw_w < -.18
                        and tracker.sign[0] * (v_lat - tracker.centre()) < -.035):
                    narrow_until = max(narrow_until, tracker.face_u(0) + .08)
                if u <= narrow_until:
                    v_cmd = min(v_cmd, self.cfg["slalom_turn_speed"])
                wanted, path_angle, lat_ref = path.track(
                    u, v_lat, dyaw_w, max(.05, abs(v_odom)),
                    k_lat=self.cfg.get("slalom_path_k_lat", 3.2),
                    k_yaw=self.cfg.get("slalom_path_k_yaw", 2.2),
                    max_turn=min(self.cfg["slalom_max_turn"], .30))
                if third is not None and all(seen):
                    wanted = exit_guard.steer(bgr, self.cfg, now_t, tracker.sign[2],
                                              u - third, dyaw_w, w_odom, wanted)
                    self.diag.update(exit_bend=exit_guard.confirmed, exit_votes=exit_guard.votes)
                if path.align_entry(u, v_lat, dyaw_w):
                    if entry_align_start is None:
                        entry_align_start = now_t
                    require(now_t - entry_align_start <= 10., "slalom entry timeout")
                    correcting = True
                    v_cmd = min(v_cmd, .018)
                    wanted = tracker.sign[0] * min(.30, self.cfg["slalom_max_turn"])
                    self.diag["entry_align"] = True
                w_cmd = safe_slalom_turn(sc, self.cfg["laser_x_offset"], v_cmd, wanted)
                self.diag.update(narrow=bool(u <= narrow_until), wanted_w=round(wanted, 3))
                note = (f"u={u:.2f} lat={v_lat:+.3f}/{lat_ref:+.3f} hd={math.degrees(dyaw_w):+.0f}/"
                        f"{math.degrees(path_angle):+.0f} boxes={sum(seen)} step={tracker.step():.2f}")
                if w_cmd != wanted:
                    note += f" guard_w={wanted:+.3f}->{w_cmd:+.3f}"
                self.diag.update(u=round(u, 3), lat=round(v_lat, 3), lat_ref=round(lat_ref, 3),
                                 heading=round(dyaw_w, 3), path_angle=round(path_angle, 3),
                                 faces=[None if tracker.face_u(k) is None else round(tracker.face_u(k), 3)
                                        for k in range(3)],
                                 edges=[None if tracker.edge_lat(k) is None else round(tracker.edge_lat(k), 3)
                                        for k in range(3)])

            elif stage == "SLALOM_BOXES":
                ox, oy, yaw_west = slalom_origin
                dx_w = px - ox
                dy_w = py - oy
                cw, sw = math.cos(yaw_west), math.sin(yaw_west)
                u = cw * dx_w + sw * dy_w       # forward progress along west straight
                v_lat = -sw * dx_w + cw * dy_w  # lateral offset (+left)
                dyaw_w = wrap(yaw_from_odom(od) - yaw_west)

                if not progress.offset and sc is not progress.last_offset_scan:
                    progress.last_offset_scan = sc
                    shift = third_box_offset(pts, progress.passes, u, v_lat, dyaw_w)
                    if shift is None:
                        progress.offset_samples.clear()
                    else:
                        progress.offset_samples = (progress.offset_samples + [shift])[-3:]
                        if len(progress.offset_samples) == 3 and np.ptp(progress.offset_samples) <= .025:
                            progress.offset = float(np.median(progress.offset_samples))
                v_lat -= progress.offset

                # Follow-the-Gap inside the 65cm lane
                gap_v_ref, gap_info = compute_slalom_gap(
                    pts, v_lat, dyaw_w, lane_half=0.31, max_amp=self.cfg["slalom_lat_amp"]
                )
                done_clear, gap_info = progress.observe(now_t, u, gap_info, pts, v_lat, dyaw_w)
                if gap_info is not None:
                    bu, by_lane, gside = gap_info
                    # Smooth lateral reference transition so the rover arcs smoothly instead of snapping
                    slalom_v_ref = 0.40 * gap_v_ref + 0.60 * slalom_v_ref
                    box_tag = f"GAP({gside},u={bu:.2f},y={by_lane:+.2f})"
                else:
                    box_tag = "GAP(clear)"

                # Close-range backup-pivot recovery BEFORE hitting emergency bumper
                if d_bump <= self.cfg["slalom_recover_m"] and slalom_recoveries < self.cfg["slalom_recover_max"]:
                    slalom_recoveries += 1
                    slalom_rec_phase = "back"
                    slalom_rec_s = 0.0
                    slalom_rec_t0 = now_t
                    slalom_rec_dir = 1.0 if slalom_v_ref >= v_lat else -1.0
                    print(
                        f"[{el:.1f}s] SLALOM_RECOVER #{slalom_recoveries}: близко к коробке ({d_bump:.2f}м) "
                        f"-> откат {self.cfg['slalom_recover_back_m']:.2f}м и доворот {'ВЛЕВО' if slalom_rec_dir > 0 else 'ВПРАВО'}!",
                        flush=True,
                    )
                    stage = "SLALOM_RECOVER"
                    continue

                if not done_clear and u > slalom_u_b1 + 1.45:
                    raise RuntimeError("unconfirmed slalom exit")
                if done_clear:
                    print(f"[{el:.1f}s] СТРОЙКА (3 КОРОБКИ) ПРОЙДЕНА! u={u:.2f}m lat={v_lat:+.2f}m -> TO_PARKING", flush=True)
                    if args.stop_after == "slalom":
                        break
                    stage = "TO_PARKING"
                    stage_s = 0.0
                    err_f = None
                    blind_since = None
                    stall_since = None
                    continue

                v_ref = slalom_v_ref
                # Live close-range side repulsor in robot frame
                repulse = 0.0
                near_box = detect_nearest_box_cluster(pts, x_min=0.04, x_max=0.40, half_y=0.22, min_points=3)
                if near_box is not None:
                    _, nby, _ = near_box
                    if abs(nby) < self.cfg["slalom_repulse_y"]:
                        push_dir = 1.0 if nby < 0.0 else -1.0
                        repulse = push_dir * (self.cfg["slalom_repulse_y"] - abs(nby)) * 1.9

                lat_err = v_ref - v_lat
                # Smooth <= 30 deg (0.52 rad) attack angle so the rover glides through all 3 boxes without stalling sideways
                yaw_des = wrap(
                    yaw_west + max(-0.52, min(0.52, self.cfg["slalom_k_lat"] * lat_err + repulse))
                )
                yaw_err = wrap(yaw_des - yaw_from_odom(od))
                s_max_w = self.cfg["slalom_max_turn"]
                w_cmd = max(-s_max_w, min(s_max_w, self.cfg["slalom_k_yaw"] * yaw_err))
                nominal_turn = w_cmd
                w_cmd = third_box_turn(w_cmd, pts, progress.passes, gap_info, u, v_lat, dyaw_w)
                approach = third_box_approach(w_cmd, pts, progress.passes, gap_info, u, v_lat, dyaw_w)
                limited = limit_transition_turn(approach, pts, progress.passes, u, dyaw_w)
                correcting = approach != w_cmd or limited != approach
                w_cmd = max(-s_max_w, min(s_max_w, limited))
                v_cmd = (
                    self.cfg["slalom_turn_speed"]
                    if (correcting or abs(yaw_err) > 0.24 or abs(lat_err) > 0.11)
                    else self.cfg["slalom_speed"]
                )
                note = f"u={u:.2f} lat={v_lat:+.2f}/{v_ref:+.2f} {box_tag}"
                if limited != approach:
                    note += f" transition={approach:+.3f}->{limited:+.3f}"
                if w_cmd != nominal_turn:
                    note += f" corner_w={nominal_turn:+.3f}->{w_cmd:+.3f}"

            # ================================================================
            # STAGE 5A: TO_PARKING (180-deg left turn from west straight to east straight)
            # ================================================================
            elif stage == "TO_PARKING":
                eastbound = abs(wrap(yaw_rel - 0.0)) < 0.28
                if stage_s >= self.cfg["park_min_s_after_slalom"] and eastbound:
                    if self.cfg.get("skip_parking", False):
                        # Start at the approach, not at the exit of a parked car.
                        # Reset both longitudinal references on the same odom sample.
                        park_origin = park_east
                        park_exit_u_east = 0.
                        passing_bays = True
                        gate_seen_east_to_west = False
                        stage = "INNER_TO_GATE"
                        stage_s = err_f = 0.
                        blind_since = stall_since = None
                        print(f"[{el:.1f}s] Мимо парковки по прямой -> INNER_TO_GATE", flush=True)
                        continue
                    parking = ParkingTarget(self.cfg)
                    print(f"[{el:.1f}s] ВЫШЛИ НА ПРЯМУЮ К ПАРКОВКЕ (s={stage_s:.2f}m, yaw={yaw_deg:+.1f}d) -> PARK_SEARCH", flush=True)
                    stage = "PARK_SEARCH"
                    stage_s = 0.0
                    park_origin = park_east
                    err_f = 0.0
                    continue

                # Turn 3 after boxes is always a 180-deg LEFT turn toward parking
                exit_lane = detect_lane_road(bgr, self.cfg, straight_mode=False)
                check_exit_lane(exit_lane)
                err_raw, pl, pr, pc = exit_lane
                if err_raw is None:
                    v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                        now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                    )
                    if stop_blind:
                        break
                else:
                    blind_since = None
                    err_f = self._smooth_err(err_raw, err_f)
                    w_cmd = self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom
                    if stage_s < .80 and not pl and pr and slalom_origin is not None:
                        ox, oy, west = slalom_origin
                        lateral_exit = (py - oy) * math.cos(west) - (px - ox) * math.sin(west)
                        w_cmd = self.right_edge_turn(w_cmd, stage_s, lateral_exit,
                                                     wrap(yaw_from_odom(od) - west), len(pr))
                    w_cmd = max(-self.cfg["max_turn"], min(self.cfg["max_turn"], w_cmd))
                    v_cmd = self.compute_curve_speed(abs(err_f))

            # ================================================================
            # STAGE 5B: PARK_SEARCH (global east-frame bay coordinates + lidar voting)
            # ================================================================
            elif stage == "PARK_SEARCH":
                # TO_PARKING can switch stages inside this very iteration.
                # Its road image has already been projected; applying the lens
                # model to that view again biases the first divider observation.
                bgr = self.raw_frame
                require(stage_s < 1.2, "parking search limit")
                left_only = self.cfg.get('park_left_only', False)
                try:
                    ready_to_turn = parking.observe(sc, pts, park_east, yaw_rel, bgr, left_only=left_only)
                finally:
                    self.diag.update(parking.search_stats(park_east))
                if left_only and (parking.free == 'right' or (parking.target is None and park_east >= .28)):
                    why = "occupied" if parking.free == "right" else "unconfirmed"
                    print(f"First bay {why} at {park_east:.3f} m, staying on the road", flush=True)
                    # Retain the approach origin, including the distance already travelled.
                    passing_bays = True
                    park_exit_u_east = 0.
                    gate_seen_east_to_west = False
                    stage = "INNER_TO_GATE"
                    stage_s = err_f = 0.
                    blind_since = stall_since = None
                    continue
                if ready_to_turn:
                    require(not left_only or parking.free == "left", "parking bay blocked")
                    park_lane = north
                    park_exit_u_east = parking.target
                    stage = "PARK_PIVOT_IN"
                    stage_s = 0.
                    continue

                # Drive dead straight east along lane via gyro
                err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=True)
                vis_term = 0.0
                if err_raw is not None and len(pr) >= 1 and len(pl) >= 1:
                    err_f = 0.4 * err_raw + 0.6 * (0.0 if err_f is None else err_f)
                    vis_term = 0.22 * max(-0.10, min(0.10, err_f))
                w_cmd = max(-0.22, min(0.22, -1.35 * yaw_rel + vis_term))
                v_cmd = self.cfg["speed_straight"]
                note = f"east={park_east:.3f} target={parking.target} samples={len(parking.centres)}"

            # ================================================================
            # STAGE 5C..5F: PARK_PIVOT_IN -> PARK_DRIVE_IN -> PAUSE >=2.3s -> REVERSE -> PIVOT_OUT
            # ================================================================
            elif stage == "PARK_PIVOT_IN":
                yaw_err = wrap(math.pi / 2.0 - yaw_rel)
                if .09 <= yaw_err <= .37:
                    parking.update(bgr, park_east, yaw_rel, north - park_lane, now_t)
                if abs(yaw_err) < 0.09 or yaw_rel >= math.pi / 2.0 - 0.06:
                    print(f"[{el:.1f}s] Повернули на Север (yaw={yaw_deg:+.1f}d) -> заезжаем в клетку!", flush=True)
                    park_entry = north
                    parking.rebase(park_entry - park_lane)
                    paint_deadline = now_t + .95
                    stage = "PARK_DRIVE_IN"
                    park_drive_s = 0.0
                    stage_s = 0.0
                    continue
                v_cmd = self.cfg["park_pivot_v"]
                w_cmd = self.cfg["park_pivot_w"]
                note = f"to+90d"

            elif stage == "PARK_DRIVE_IN":
                park_drive_s = north - park_entry
                require(stage_s <= self.cfg["park_entry_dist"] + .10, "parking progress inconsistent")
                d_front_bay, _ = corridor_distance(pts, 0.16, min_points=3, x_min=0.08, x_max=1.5)
                require(abs(park_east - parking.target) <= .12, "parking axis out of bounds")
                require(park_drive_s >= .14 or d_front_bay >= .85, "parking entrance blocked")
                parking.update(bgr, park_east, yaw_rel, park_drive_s, now_t)
                goal = parking.stop_depth(self.cfg, park_entry-park_lane)
                self.diag.update(park_free=parking.free, park_divider_m=parking.divider,
                                 park_entry_m=parking.entrance, park_back_m=parking.back,
                                 park_width_m=parking.width, park_goal_m=goal,
                                 park_axis_source=parking.side_source,
                                 park_entry_source=parking.entry_source,
                                 park_back_source=parking.back_source)
                stopping = park_drive_s >= goal or d_front_bay <= self.cfg["park_front_stop_m"]
                if not self.parking_clearance(parking, park_east, yaw_rel, park_drive_s, stopping):
                    yield "mission_stop", 0., 0.
                    return
                # Collect independent observations before any straight drive into the bay.
                if not parking.confirmed(now_t):
                    if parking.entry_confirmed or now_t >= paint_deadline or park_drive_s >= .055:
                        self._stop("mission_error", check="parking paint lost")
                        yield "mission_stop", 0., 0.
                        return
                    parking.waited_for_paint = True
                    yield stage, 0., 0.
                    continue
                parking.entry_confirmed = True
                if stopping:
                    print(f"[{el:.1f}s] В КЛЕТКЕ ПАРКОВКИ (d_in={park_drive_s:.2f}m) -> ПАУЗА {self.cfg['park_pause_s']} с в Hold!", flush=True)
                    yield from self.parking_hold()
                    od_r = self.last["/odom"][1]
                    prev_x, prev_y = od_r.pose.pose.position.x, od_r.pose.pose.position.y
                    stopped_north = ((prev_y - start_y) * math.cos(yaw0)
                                     - (prev_x - start_x) * math.sin(yaw0))
                    stopped_east = ((prev_x - start_x) * math.cos(yaw0)
                                    + (prev_y - start_y) * math.sin(yaw0) - park_origin)
                    if not self.parking_clearance(parking, stopped_east,
                                                  wrap(yaw_from_odom(od_r) - yaw0),
                                                  stopped_north - park_entry, True):
                        yield "mission_stop", 0., 0.
                        return
                    if args.stop_after == "parking":
                        break
                    stage = "PARK_REVERSE"
                    stage_s = 0.0
                    park_return = stopped_north - park_lane
                    require(0. < park_return < self.cfg["park_reverse_limit_m"],
                            "parking return outside bounds")
                    print(f"[{clock() - t0:.1f}s] Выезд к полосе, до точки поворота {park_return:.3f} м", flush=True)
                    continue
                v_cmd = .085
                if (goal - park_drive_s > .15 and
                        abs(wrap(math.pi / 2 - yaw_rel)) < .12 and d_front_bay > .55):
                    v_cmd = .10
                w_cmd = parking_turn(yaw_rel, park_east - parking.target,
                                     goal - park_drive_s)
                note = f"in={park_drive_s:.2f}m east={park_east:.3f} target={parking.target:.3f}"

            elif stage == "PARK_REVERSE":
                # Gyro-stabilized reverse back onto the eastbound lane
                # The pivot and coast after the stop request both affect the return.
                # Stop reversing at the measured lane coordinate, in either bay.
                remaining = north - park_lane
                require(stage_s < self.cfg["park_reverse_limit_m"], "parking reverse limit")
                if remaining <= .005:
                    print(f"[{el:.1f}s] Выехали задом на полосу (s_rev={stage_s:.2f}m, yaw={yaw_deg:+.1f}d) -> поворот на Восток!", flush=True)
                    stage = "PARK_PIVOT_OUT"
                    stage_s = 0.0
                    continue
                v_cmd = self.cfg["park_reverse_v"]
                w_cmd = max(
                    -0.30,
                    min(0.30, self.cfg["park_reverse_k_yaw"] * wrap(math.pi / 2.0 - yaw_rel)),
                )
                note = f"rev={stage_s:.2f}/{park_return:.2f} remaining={remaining:.3f}"

            elif stage == "PARK_PIVOT_OUT":
                yaw_err = wrap(0.0 - yaw_rel)
                # Курс с учётом набранной угловой скорости: остановить поворот заранее.
                settle = self.cfg.get("park_pivot_lead_s", .45)
                predicted = wrap(yaw_rel + settle * w_odom)
                if (abs(yaw_err) < 0.10 and abs(w_odom) < self.cfg.get("park_pivot_settle_rps", .15)
                        or stage_s > .60):
                    print(f"[{el:.1f}s] ПАРКОВКА ЗАВЕРШЕНА (yaw={yaw_deg:+.1f}d) -> INNER_TO_GATE!", flush=True)
                    stage = "INNER_TO_GATE"
                    stage_s = 0.0
                    err_f = None
                    blind_since = None
                    gate_seen_east_to_west = False
                    continue
                v_cmd = self.cfg["park_pivot_v"]
                # Пока до курса далеко — прежняя постоянная скорость поворота. Ближе —
                # пропорционально прогнозу курса, в обе стороны, чтобы вернуть перелёт.
                w_cmd = max(-self.cfg["park_pivot_w"], min(self.cfg["park_pivot_w"], -2.0 * predicted))
                if predicted > .35:
                    w_cmd = -self.cfg["park_pivot_w"]
                note = f"to0d pred={math.degrees(predicted):+.0f}"

            # ================================================================
            # STAGE 6: INNER_TO_GATE (180-deg right hairpin -> 40cm lane -> gate stop & wait)
            # ================================================================
            elif stage == "INNER_TO_GATE":
                westbound = abs(wrap(yaw_rel - math.pi)) < 0.42
                if westbound and stage_s >= 1.2:
                    gate_seen_east_to_west = True

                red_px, red_cols = detect_gate_bar(bgr, self.cfg)
                hit_wl, wfrac, wrows = detect_white_stopline(bgr, self.cfg)
                # Запасная остановка по лидару, если камера не увидела стоп-линию. В BumpLine
                # флажок искали в ±6,5 см от оси, а он стоит в 5–12 см от неё (13:41) —
                # в коридор попадал только его край. Теперь ширина равна коридору корпуса.
                d_gate_arm, _ = corridor_distance(pts, self.cfg.get("gate_body_half_m", .15),
                                                  min_points=2, x_min=0.06, x_max=0.60)
                note = f"r={red_px} wl={wrows} ga={min(9.9, d_gate_arm):.2f}"

                if gate_seen_east_to_west and stage_s >= self.cfg["gate_min_s_after_park"] and westbound:
                    # Стоп у белой стоп-линии (камера) или, если камера её не увидела, по лидару.
                    # Линия в 38 см до стрелы, нос робота в 4,8 см перед ведущей осью, выбег 2–4 см.
                    # В BumpLine лидар останавливал при 0,38 м до флажка: нос оказывался за линией.
                    should_stop = hit_wl or (d_gate_arm <= self.cfg.get("gate_lidar_stop_m", .50))
                    if should_stop:
                        why = f"stopline(rows={wrows})" if hit_wl else f"gate_lidar({d_gate_arm:.2f}m)"
                        print(
                            f"[{el:.1f}s] СТОП ПЕРЕД ШЛАГБАУМОМ ({why}, ga={min(9.99, d_gate_arm):.2f}m, r={red_px}) -> ЖДЁМ ПОДНЯТИЯ!",
                            flush=True,
                        )
                        yield from self.pause(0.0, "gate_wait")

                        # Ждём в Hold. Правило открытия описано в gate.py: лидар сначала видит
                        # флажок опущенной стрелы, потом пустой коридор корпуса и пустое место
                        # флажка gate_open_scans сканов подряд. По одному пропаданию красного
                        # в кадре робот не едет (BumpLine ехал, если красного было меньше 250).
                        t_gw = clock()
                        watch = GateWatch(self.cfg)
                        max_red = min(1800, red_px)
                        last_glog = t_gw
                        gate_scan = None
                        gate_stamp = None
                        while clock() - t_gw < self.cfg["gate_wait_timeout_s"]:
                            yield "gate_wait",0.,0.
                            require(self.mode == 4, "Hold lost at gate")
                            bgr_g = self.last["/camera/image_raw"][1]
                            rpx, _ = detect_gate_bar(bgr_g, self.cfg)
                            if rpx < 2000:
                                max_red = max(max_red, rpx)
                            saw_red = max_red >= self.cfg["gate_red_closed_px"]
                            current_scan = self.last["/scan"][1]
                            stamp = getattr(getattr(current_scan, "header", None), "stamp", None)
                            key = None if stamp is None else (stamp.sec, stamp.nanosec)
                            if current_scan is not gate_scan and (key is None or gate_stamp is None or key > gate_stamp):
                                gate_scan, gate_stamp = current_scan, key
                                watch.update(scan_points_robot(gate_scan, self.cfg["laser_x_offset"]),
                                             settled=(clock() - t_gw) >= 1.4,
                                             red_gone=saw_red and rpx <= .42 * max_red,
                                             raw=self.raw_frame,
                                             heading=wrap(yaw_from_odom(self.last["/odom"][1])-yaw0-math.pi))
                            self.diag.update(gate_camera_saw_red=bool(saw_red), gate_red_px=int(rpx),
                                             gate_red_max=int(max_red), **watch.diag())
                            if clock() - last_glog >= 1.5:
                                last_glog = clock()
                                print(
                                    f"  жду шлагбаум... t={clock() - t_gw:.1f}s флажок: точек={watch.flag_points} "
                                    f"сбоку={watch.flag_v} (видел опущенной={watch.saw_closed}) "
                                    f"в коридоре корпуса={watch.body_points} red_px={rpx} подряд={watch.open_streak}",
                                    flush=True,
                                )
                            if watch.is_open:
                                print(
                                    f"[{clock() - t0:.1f}s] ШЛАГБАУМ ОТКРЫТ (флажок ушёл, в коридоре пусто, red={rpx})! ЕДЕМ К ФИНИШУ!",
                                    flush=True,
                                )
                                break
                        else:
                            print("Тайм-аут ожидания шлагбаума — завершаем безопасно.", flush=True)
                            self._stop("gate_timeout", waited_s=round(clock() - t_gw, 1),
                                       saw_closed=bool(watch.saw_closed),
                                       lift_confirmed=bool(watch.lifted or watch.visual),
                                       saw_red=bool(max_red >= self.cfg["gate_red_closed_px"]),
                                       flag_points=int(watch.flag_points),
                                       body_points=int(watch.body_points))
                            break

                        if args.stop_after == "gate":
                            break
                        # Align heading tightly along the westbound gate corridor (+/-7 deg) so we never drift into the post
                        od_g = self.last["/odom"][1]
                        cur_yaw_rel = wrap(yaw_from_odom(od_g) - yaw0)
                        gate_pass_yaw = wrap(math.pi + max(-0.12, min(0.12, wrap(cur_yaw_rel - math.pi))))
                        stage = "TO_FINISH"
                        stage_s = 0.0
                        err_f = None
                        blind_since = None
                        od_r = self.last["/odom"][1]
                        prev_x, prev_y = od_r.pose.pose.position.x, od_r.pose.pose.position.y
                        continue

                # Drive straight east past the remaining parking bay before entering the 180-deg right hairpin!
                straight_clear_m = max(0.12, 1.08 - park_exit_u_east)
                # После выезда курс каждый раз проваливается вправо на 17–25° (13:41: −20,6°),
                # а шпилька начинается только через ~2,3 м на восток от начала поиска клетки.
                # Ниже по коду стоит правило «курс правее −15° — это уже шпилька, крути вправо».
                # При выезде из дальней клетки прямой участок всего 0,12 м, и правило включалось
                # прямо на выезде: робот уходил вправо поперёк трассы. Поэтому до
                # hairpin_min_east_m при курсе правее −7° робот сначала возвращается к востоку
                # по гироскопу и только потом едет по разметке.
                before_hairpin = (park_east < self.cfg.get("hairpin_min_east_m", 2.0)
                                  and not gate_seen_east_to_west)
                # Stay on the main road while the yellow boundary is dashed.
                # The two 52 cm bays and the approach fit before the 2 m bend.
                if passing_bays and (park_east >= 1.35 or gate_seen_east_to_west):
                    passing_bays = False
                    err_f = None
                if passing_bays:
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=True)
                    correction = 0.
                    if err_raw is not None and len(pl) and len(pr):
                        err_f = .4 * err_raw + .6 * err_f
                        correction = .22 * max(-.10, min(.10, err_f))
                    w_cmd = max(-.22, min(.22, -1.35 * yaw_rel + correction))
                    v_cmd = self.cfg["speed_straight"]
                    note = f"pass_bays east={park_east:.2f}"
                elif stage_s < straight_clear_m or (before_hairpin and yaw_rel < -.12):
                    w_cmd = max(-0.18, min(0.18, -1.35 * yaw_rel))
                    v_cmd = self.cfg["speed_straight"]
                    # Heading control alone is insufficient to raise speed.
                    return_error = detect_lane_road(bgr, self.cfg, straight_mode=True)[0]
                    note = f"clear_park {stage_s:.2f}/{straight_clear_m:.2f}"
                else:
                    l_scale = self.cfg["gate_lane_scale"] if gate_seen_east_to_west else 0.76
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=False, lane_scale=l_scale)
                    if err_raw is None:
                        if not gate_seen_east_to_west:
                            # Inside 180-deg RIGHT hairpin to gate: if blind, keep turning RIGHT around inner white tip
                            v_cmd = self.cfg["speed_turn_sharp"]
                            w_cmd = -0.28
                        else:
                            v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                                now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                            )
                            if stop_blind:
                                break
                    else:
                        blind_since = None
                        return_error = err_raw
                        if not gate_seen_east_to_west:
                            # Prevent crossing the left yellow line into the adjacent zig-zag lane!
                            err_raw = min(0.06, err_raw)
                        err_f = self._smooth_err(err_raw, err_f)
                        w_cmd = max(
                            -self.cfg["max_turn"],
                            min(self.cfg["max_turn"], self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom),
                        )
                        if not gate_seen_east_to_west:
                            # Enforce right-hand hairpin progression (0 deg -> -90 deg -> -180 deg)
                            w_cmd = min(0.04, w_cmd)
                            if -145.0 < yaw_deg < -15.0:
                                w_cmd = min(-0.09, w_cmd)
                        v_cmd = self.compute_curve_speed(abs(err_f))

                if (gate_seen_east_to_west and westbound and not passing_bays
                        and stage_s >= self.cfg["gate_min_s_after_park"] and err_raw is not None):
                    limited = gate_approach_turn(w_cmd, wrap(yaw_rel-math.pi), w_odom, pts)
                    if limited < w_cmd:
                        note += f" align={w_cmd:.3f}->{limited:.3f}"
                        w_cmd = limited
                        return_error = None
                if hit_wl or d_gate_arm < .60:
                    return_error = None

            # ================================================================
            # STAGE 7: TO_FINISH (pass gate -> 2nd hairpin left -> checkered finish -> stop!)
            # ================================================================
            elif stage == "TO_FINISH":
                eastbound = abs(wrap(yaw_rel - 0.0)) < 0.35
                east = (px-start_x)*math.cos(yaw0) + (py-start_y)*math.sin(yaw0)
                # На выходе из шпильки линия видна под углом, а при полном
                # выравнивании она уже под камерой. Расстояние на виде сверху
                # измерено вдоль полосы и не требует повторной проекции.
                bend = -.85 <= yaw_rel < -.35 and not finish_aligned
                if stage_s >= self.cfg["finish_min_s_after_gate"] and (eastbound or bend):
                    if finish_origin is None:
                        finish_origin = east
                    finish_east_s = east - finish_origin
                    if finish.seam is None:
                        if eastbound:
                            distance = detect_finish_line(bgr, self.cfg)
                        else:
                            distance = None
                        if distance is not None:
                            finish.observe(finish_east_s, yaw_rel, distance)
                        else:
                            finish.observe(finish_east_s, 0., finish_on_bend(bgr, self.cfg, yaw_rel))
                    if finish.seam is not None and eastbound:
                        finish_aligned = True
                    note = f"east={finish_east_s:.3f} checks={len(finish.samples)}"
                    if finish.seam is not None:
                        front, rear = finish.clearances(finish_east_s, yaw_rel)
                        note += f" seam={finish.seam:.3f} front={front:.3f} rear={rear:.3f}"
                        if rear <= .030:
                            self.stats = note + " rear_margin"
                            yield "finish_unconfirmed", 0., 0.
                            return
                        self.diag.update(finish_front_m=round(front, 4), finish_rear_m=round(rear, 4))
                        if not finish_aligned and front >= -.10:
                            self.stats = note + " finish_heading_lost"
                            yield "finish_unconfirmed", 0., 0.
                            return
                        if front >= self.cfg["finish_clearance_m"]:
                            self.stats = note
                            yield "finished", 0., 0.
                            return
                    elif finish_east_s >= self.cfg["finish_fallback_east_m"]:
                        self.stats = note + " marking_missing"
                        yield "finish_unconfirmed", 0., 0.
                        return
                elif finish.seam is not None:
                    self.stats = "finish_heading_lost"
                    yield "finish_unconfirmed", 0., 0.
                    return
                else:
                    finish.samples.clear()

                if stage_s < 0.62:
                    # Drive straight through the open barrier gate + gentle lidar side-post centering
                    blind_since = None
                    err_f = 0.0
                    post_push = 0.0
                    near_post = detect_nearest_box_cluster(pts, x_min=0.04, x_max=0.38, half_y=0.17, min_points=3)
                    if near_post is not None:
                        _, npy, _ = near_post
                        if abs(npy) < 0.16:
                            post_push = (1.0 if npy < 0.0 else -1.0) * 0.12
                    w_cmd = max(-0.20, min(0.20, 1.35 * wrap(gate_pass_yaw - yaw_rel) + post_push))
                    v_cmd = self.cfg["speed_straight"]
                    note = f"gate_pass s={stage_s:.2f}"
                else:
                    l_scale = self.cfg["gate_lane_scale"] if stage_s < 1.2 else 0.88
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=False, lane_scale=l_scale)
                    if err_raw is None:
                        if not eastbound and stage_s >= 0.90:
                            # Inside 2nd (LEFT) hairpin around yellow tip toward finish
                            v_cmd = self.cfg["speed_turn_sharp"]
                            w_cmd = 0.28
                        else:
                            v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                                now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                            )
                            if stop_blind:
                                break
                    else:
                        blind_since = None
                        err_f = self._smooth_err(err_raw, err_f)
                        w_cmd = max(
                            -self.cfg["max_turn"],
                            min(self.cfg["max_turn"], self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom),
                        )
                        if finish_origin is None:
                            return_error = err_raw
                        # Шпилька влево: курс идёт -180° -> -90° -> 0°. Пока робот не довернул до
                        # востока, вправо его не уводим (как в BumpLine). Но если он перелетел
                        # курс (от +20° до +100°), запрет снимается: иначе к оси полосы он
                        # возвращался со скоростью 0,06 рад/с, в модели — с курсом +27° на финише.
                        overshoot = .35 <= yaw_rel <= 1.75
                        if not eastbound and not overshoot and stage_s >= 1.15:
                            # Keep turning LEFT around the 2nd hairpin (-180 -> -90 -> 0 deg) without drifting right
                            w_cmd = max(-0.06, w_cmd)
                        v_cmd = self.compute_curve_speed(abs(err_f))

            # ================================================================
            if return_error is not None:
                v_cmd, w_cmd = self.return_speed(stage, stage_s, yaw_rel, v_cmd, w_cmd,
                                                 w_odom, return_error, pts)

            # Use net progress down the straight. Rocking against a ridge or
            # gyro noise must not restart the timeout every camera frame.
            on_bumps = stage == "BUMPS_ZIGZAG" and self.bump_start <= stage_s <= self.bump_end
            if on_bumps and v_cmd > .05:
                along = (py-start_y)*math.cos(yaw0) - (px-start_x)*math.sin(yaw0)
                if progress_mark is None or along >= progress_mark[0] + .015:
                    progress_mark = (along, now_t)
                require(now_t - progress_mark[1] < 2., "no progress on bumps")
            else:
                progress_mark = None

            # The slow-turn assist must not override the bump speed decision.
            if stage == "TO_FINISH" and finish.seam is not None:
                stall_since, boost_until = None, -1.
                remaining = self.cfg["finish_clearance_m"] - front
                # Довернуть до горизонта прямой, затем гасить рыскание.
                # Допустимая скорость лишь уменьшается. Запас учитывает
                # задержку одометрии и выбег до физической остановки.
                if remaining > .12:
                    v_cmd = min(v_cmd, .095)
                else:
                    v_cmd = min(v_cmd, self.cfg["finish_approach_mps"])
                yaw_correction = -1.35 * yaw_rel - .35 * w_odom
                w_cmd = max(-.30, min(.30, yaw_correction))
            elif on_bumps or (stage == "SLALOM_BOXES" and correcting):
                stall_since, boost_until = None, -1.
            elif stage in ("BUMPS_ZIGZAG", "TO_PARKING", "INNER_TO_GATE", "TO_FINISH", "SLALOM_BOXES"):
                if v_cmd > 0.02 and abs(v_odom) < 0.012 and abs(w_odom) < 0.045:
                    if stall_since is None:
                        stall_since = now_t
                    elif (now_t - stall_since) >= self.cfg["stall_detect_s"]:
                        boost_until = now_t + self.cfg["stall_boost_s"]
                        stall_since = None
                else:
                    stall_since = None
                if now_t < boost_until:
                    v_cmd = max(v_cmd, self.cfg["stall_boost_v"])
                    note = (note + " BOOST").strip()

            # Помощь при трогании. Только там, где runtime уже допускает большую скорость,
            # и только если в защитном секторе лидара пусто: при v > 0,09 узел проверяет
            # препятствия по сырому порогу 0,35 м, и этот порог мы не трогаем.
            boost_v = None
            turn_cap = None
            # No launch pulses on the ridges. Only the straight controller may sustain .18.
            if stage == "BUMPS_ZIGZAG" and not on_bumps:
                boost_v, turn_cap = min(self.cfg.get("launch_mps", .18), self.cfg["speed_bumps_straight"]), .18
            elif stage in ("INNER_TO_GATE", "TO_FINISH"):
                precise = stage == "TO_FINISH" and finish.seam is not None
                near_gate = stage == "INNER_TO_GATE" and (hit_wl or d_gate_arm < .60)
                if not precise and not near_gate:
                    boost_v, turn_cap = min(self.cfg.get("launch_mps", .18),
                                            self.cfg["post_park_straight_mps"]), .21
            if boost_v is not None and scan_fault(sc.ranges, sc.angle_min + math.pi, sc.angle_increment,
                                                  sc.range_min, sc.range_max) is not None:
                boost_v = None
            if stage in ("BUMPS_ZIGZAG", "INNER_TO_GATE", "TO_FINISH") and v_cmd >= .05:
                if self.launch_stage != stage:
                    self.launch = LaunchAssist(self.cfg)
                    self.launch_stage = stage
                if self.launch.overdue(now_t, px, py, yaw_from_odom(od)):
                    self._stop("launch_stalled", attempts=self.launch.attempts,
                               waited_s=round(now_t - self.launch.origin[0], 2))
                    yield "mission_stop", 0., 0.
                    return
            launched = self.launch.request(now_t, v_cmd, v_odom, w_odom, boost_v)
            if launched != v_cmd:
                v_cmd = launched
                w_cmd = max(-turn_cap, min(turn_cap, w_cmd))
                note = (note + " LAUNCH").strip()
            self.diag.update(v_cmd=round(v_cmd, 3), w_cmd=round(w_cmd, 3), note=note,
                             err=None if err_raw is None else round(err_raw, 3),
                             launches=self.launch.count)

            if stage == "SPRINT_STRIPES":
                self.stats = f"axle={dist:.3f} lateral={lateral:.3f} clear={clear} stripes={stripes_seen_dist} target={self.stripe_target(stripes_seen_dist):.3f}"
            elif stage == "BUMPS_ZIGZAG":
                err_s = "None" if err_raw is None else f"{err_raw:.3f}"
                self.stats = f"s={stage_s:.3f} yaw={yaw_deg:.1f} err={err_s} stable={stable_curve} bars={bars} tracking={self.exit_tracking} w={w_cmd:.3f} bumps={on_bumps} fast={v_cmd == self.cfg['speed_bumps_straight']}"
            elif stage == "SLALOM_BOXES":
                self.stats = f"{note} confirmed={len(progress.passes)} centre={progress.offset:+.3f}"
            elif stage in ("PARK_SEARCH", "PARK_DRIVE_IN", "PARK_REVERSE", "INNER_TO_GATE", "TO_FINISH"):
                self.stats = f"s={stage_s:.3f} yaw={yaw_deg:.1f} w={w_cmd:.3f} {note}"
            else:
                self.stats = ""
            yield stage,v_cmd,w_cmd
        if clock()-t0 >= args.max_time:
            self._stop("time_limit", last_stage=stage)
        yield "time_limit" if clock()-t0 >= args.max_time else "mission_stop",0.,0.
