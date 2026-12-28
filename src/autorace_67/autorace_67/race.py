"""One attempt, from the start lights to the finish gate."""

from math import atan2, cos, hypot, isfinite, pi, sin, sqrt


class Travel:
    """Track travelled distance in the continuous odom frame, including reverse."""

    def __init__(self):
        self.pose = None
        self.stamp = None
        self.distance = 0.0
        self.speed = 0.0
        self.frame = None

    def update(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        point, q = msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        if not all(map(isfinite, (point.x, point.y, q.x, q.y, q.z, q.w, v.x, v.y, w.z))):
            return False
        norm = sqrt(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2)
        if not 0.98 < norm < 1.02 or stamp <= 0 or not msg.header.frame_id:
            return False
        frame = (msg.header.frame_id, msg.child_frame_id)
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), norm ** 2 - 2 * (q.y ** 2 + q.z ** 2))
        if self.pose is not None:
            dt = stamp - self.stamp
            delta = hypot(point.x - self.pose[0], point.y - self.pose[1])
            if dt <= 0 or self.frame != frame or delta > 0.04 + min(dt, 0.5) * 0.75:
                return False
            self.distance += delta
        self.pose = (point.x, point.y, yaw)
        self.stamp = stamp
        self.frame = frame
        self.speed = hypot(v.x, v.y) + abs(w.z) * 0.11
        return True


class Race:
    def __init__(self, start, middle, end, *, construction_after_m=0.0,
                 construction_lateral_m=None, parking_timeout_s=25.):
        self.start = start
        self.middle = middle
        self.end = end
        if not isfinite(construction_after_m) or construction_after_m < 0:
            raise ValueError('Invalid distance to construction')
        self.construction_after_m = construction_after_m
        self.construction_lateral_m = construction_lateral_m
        self.section = 'start'
        self.stage = 'waiting_for_light'
        self.origin = None
        self.origin_pose = None
        self.green_time = None
        self.parking_start_path = None
        if not isfinite(parking_timeout_s) or parking_timeout_s <= 0:
            raise ValueError('Invalid parking timeout')
        self.parking_timeout_s = parking_timeout_s
        self.parking_started = None

    def step(self, frame, scan, travel, now, lane, steer, scan_yaw=0.0):
        if self.origin is None:
            self.origin = travel.distance
            self.origin_pose = travel.pose
        path = travel.distance - self.origin
        if self.green_time is not None and now - self.green_time >= 240.0:
            self.section = self.stage = 'time_limit'
        if self.section in ('finished', 'time_limit'):
            return 0.0, 0.0
        if self.section == 'start':
            self.stage, speed, complete = self.start.step(frame, path, travel.speed, now)
            if speed > 0 and self.green_time is None:
                self.green_time = now
            command = steer(speed) if speed > 0 and lane is not None else (0.0, 0.0)
            if complete:
                self.section = 'middle'
            return command
        if self.section == 'middle':
            if path < self.construction_after_m:
                self.stage = 'lane_to_construction'
                # Bumps at 4.49 and 5.18 m from the start. Keep the cap until
                # the rear caster has cleared the second bump.
                if lane and 4.20 <= path <= 5.55 and lane[0] > 0.10:
                    return 0.10, lane[1] * 0.10 / lane[0]
                return lane or (0.0, 0.0)
            if self.construction_lateral_m is not None and self.middle.road is None:
                x, y, yaw = self.origin_pose
                offset = self.construction_lateral_m
                self.middle.road = (x - sin(yaw) * offset, y + cos(yaw) * offset, yaw + pi)
            self.stage, v, w, complete = self.middle.step(
                frame, scan.ranges, scan.angle_min + scan_yaw, scan.angle_increment, travel.pose,
                travel.speed, now, lane)
            if self.stage == 'parking_search':
                if self.parking_start_path is None:
                    self.parking_start_path = path
                    self.parking_started = now
                elif (path - self.parking_start_path >= 4.0
                      or now - self.parking_started >= self.parking_timeout_s):
                    # Continue towards the gate if neither bay was confirmed before passing it.
                    self.stage = 'parking_skipped'
                    self.section = 'end'
                    return 0., 0.
            if complete:
                self.section = 'end'
        else:
            self.stage, v, w, complete = self.end.step(
                frame, path, travel.speed, now, lane, yaw_rad=travel.pose[2])
            if complete:
                self.section = self.stage = 'finished'
                return 0.0, 0.0
        return v, w
