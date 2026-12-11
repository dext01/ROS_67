"""Start light and timed straight. Distances refer to the driven axle."""

from math import hypot, isfinite

import cv2


ZONE_START_M = 0.16 + 2.38
ZONE_END_M = ZONE_START_M + 0.36
ZONE_CENTRE_M = (ZONE_START_M + ZONE_END_M) / 2


def _lamps(mask, frame_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centres = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (max(2, frame_area * 0.000005) <= area <= frame_area * 0.01
                and 0.6 <= w / h <= 1.65 and area >= 0.20 * w * h):
            centres.append((x + w / 2, y + h / 2))
    return centres


def _light(frame, roi):
    """Report a stop aspect or one unambiguous green lamp in the calibrated ROI."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = roi
    crop = frame[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
    if not crop.size:
        return False, None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # OpenCV hue wraps at 180. The first interval includes red and amber.
    stop = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 105), (37, 255, 255)),
                          cv2.inRange(hsv, (166, 100, 105), (179, 255, 255)))
    if _lamps(stop, height * width):
        return True, None
    green = cv2.inRange(hsv, (43, 82, 95), (92, 255, 255))
    candidates = _lamps(green, height * width)
    return False, candidates[0] if len(candidates) == 1 else None


class StartSection:
    def __init__(self, *, light_roi=(0.50, 0.02, 0.99, 0.62),
                 sprint_mps=0.26, brake_lead_m=0.08):
        x0, y0, x1, y1 = light_roi
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError('light_roi must be normalized x0, y0, x1, y1')
        if not (0 < sprint_mps <= 0.3 and 0 <= brake_lead_m <= 0.18):
            raise ValueError('invalid sprint speed or braking lead')
        self.light_roi = tuple(light_roi)
        self.sprint_mps = sprint_mps
        self.brake_at_m = ZONE_CENTRE_M - brake_lead_m
        self.stage = 'wait_green'
        self.saw_stop_light = False
        self.green_count = 0
        self.green_centre = None
        self.last_time = None
        self.stationary_since = None
        self.stationary_at = None

    def step(self, frame, path_m, speed_mps, now_s):
        """Call on each new BGR frame with fresh odometry in the same time domain."""
        if not all(map(isfinite, (path_m, speed_mps, now_s))) or path_m < 0:
            self.green_count = 0
            self.stationary_since = None
            return 'start_invalid_data', 0.0, False
        if self.last_time is not None and not 0 < now_s - self.last_time <= 0.4:
            self.green_count = 0
            self.stationary_since = None
        self.last_time = now_s

        if self.stage == 'wait_green':
            stop_light, centre = _light(frame, self.light_roi)
            self.saw_stop_light |= stop_light
            if centre is None or not self.saw_stop_light:
                self.green_count = 0
            else:
                if self.green_centre and hypot(centre[0] - self.green_centre[0],
                                               centre[1] - self.green_centre[1]) > frame.shape[1] * 0.025:
                    self.green_count = 0
                self.green_count += 1
            self.green_centre = centre
            if self.green_count < 3:
                return self.stage, 0.0, False
            self.stage = 'sprint'

        if self.stage == 'sprint':
            if path_m < self.brake_at_m:
                return self.stage, self.sprint_mps, False
            self.stage = 'brake_hold'

        if self.stage == 'brake_hold':
            if abs(speed_mps) > 0.01:
                self.stationary_since = None
            elif self.stationary_since is None or abs(path_m - self.stationary_at) > 0.005:
                self.stationary_since = now_s
                self.stationary_at = path_m
            elif now_s - self.stationary_since >= 1.0:
                self.stage = 'brake_complete' if ZONE_START_M <= path_m <= ZONE_END_M else 'brake_missed'
        return self.stage, 0.0, self.stage in ('brake_complete', 'brake_missed')
