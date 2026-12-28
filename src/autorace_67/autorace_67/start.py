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


def red_halo(hsv):
    if hsv.shape[1] > 80:
        return False
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, 75, 85), (9, 255, 255)),
                         cv2.inRange(hsv, (171, 75, 85), (179, 255, 255)))
    adjacent = cv2.boxFilter(red, cv2.CV_32F, (5, 5), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    return bool(((adjacent >= 6 * 255) & (hsv[:, :, 2] >= 210)).any())


def brake_stripes(frame):
    """Require two distinct broad bands, not the yellow side tape."""
    h, w = frame.shape[:2]
    crop = frame[int(.58*h):int(.98*h), int(.28*w):int(.72*w)]
    if not crop.size:
        return False
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV),
                       (9, 48, 135), (36, 255, 255))
    runs = cv2.connectedComponentsWithStats((mask.mean(axis=1) > 170).astype('uint8'))[2]
    rows = [y for _, y, _, n, _ in runs[1:] if .007*h <= n <= .085*h]
    return len(rows) >= 2 and rows[-1] - rows[0] >= .045*h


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
    # A small red LED can have an almost white centre after JPEG compression.
    # Treat the red halo as a prohibiting aspect.
    if red_halo(hsv):
        return True, None
    if _lamps(stop, height * width):
        return True, None
    green = cv2.inRange(hsv, (43, 82, 95), (92, 255, 255))
    # The LED has a clipped white core. Join broken edges inside its small housing.
    if green.shape[1] <= width * .10:
        green = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    candidates = _lamps(green, height * width)
    return False, candidates[0] if len(candidates) == 1 else None


class StartSection:
    def __init__(self, *, light_roi=(0.50, 0.02, 0.99, 0.62),
                 sprint_mps=0.26, brake_lead_m=0.08, stop_frames=1, visual_brake=False,
                 zone_start_m=ZONE_START_M, zone_end_m=ZONE_END_M):
        x0, y0, x1, y1 = light_roi
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError('light_roi must be normalized x0, y0, x1, y1')
        if not (0 < sprint_mps <= 0.3 and 0 <= brake_lead_m <= 0.18):
            raise ValueError('invalid sprint speed or braking lead')
        if not isinstance(stop_frames, int) or stop_frames < 1:
            raise ValueError('stop_frames must be a positive integer')
        self.light_roi = tuple(light_roi)
        self.sprint_mps = sprint_mps
        self.visual_brake = visual_brake
        self.stripe_count = 0
        self.slow_approach = False
        if not (isfinite(zone_end_m) and 0 < zone_start_m < zone_end_m
                and brake_lead_m <= (zone_end_m-zone_start_m)/2 + 1e-8):
            raise ValueError('Invalid braking interval or lead')
        self.zone_start_m, self.zone_end_m = zone_start_m, zone_end_m
        self.brake_at_m = (zone_start_m + zone_end_m)/2 - brake_lead_m
        self.stop_frames = stop_frames
        self.stage = 'wait_green'
        self.saw_stop_light = False
        self.stop_count = 0
        self.green_count = 0
        self.green_centre = None
        self.last_time = None
        self.stationary_since = None
        self.stationary_at = None
        self.other_side_frames = 0

    def step(self, frame, path_m, speed_mps, now_s):
        """Call on each new BGR frame with fresh odometry in the same time domain."""
        if not all(map(isfinite, (path_m, speed_mps, now_s))) or path_m < 0:
            self.saw_stop_light = False
            self.stop_count = 0
            self.stripe_count = 0
            self.green_count = 0
            self.stationary_since = None
            return 'start_invalid_data', 0.0, False
        if self.last_time is not None and not 0 < now_s - self.last_time <= 0.4:
            self.saw_stop_light = False
            self.stop_count = 0
            self.stripe_count = 0
            self.green_count = 0
            self.stationary_since = None
        self.last_time = now_s

        if self.stage == 'wait_green':
            if getattr(self, 'track_signal', False):
                side = getattr(self, 'signal_side', 'left')
                red, green = track_light(frame, side)
                # Диагностика второго сектора никогда не даёт разрешение на старт.
                opposite = []
                if not red and not green and side in ('left', 'right'):
                    opposite, _ = track_light(frame, 'right' if side == 'left' else 'left')
                self.other_side_frames = self.other_side_frames + 1 if len(opposite) == 1 else 0
                anchor = getattr(self, 'signal_anchor', None)
                if self.stop_count == 0 and not self.saw_stop_light:
                    anchor = None
                if anchor is None and len(red) == 1 and not green:
                    anchor = self.signal_anchor = red[0]
                stop_light = bool(anchor and any(abs(x-anchor[0]) <= 10 and abs(y-anchor[1]) <= 24 for x,y in red))
                centre = None
                if anchor and len(green) == 1 and not stop_light:
                    x,y = green[0]
                    if abs(x-anchor[0]) <= 10 and -4 <= y-anchor[1] <= 38:
                        centre = green[0]
            else:
                stop_light, centre = _light(frame, self.light_roi)
            if stop_light:
                self.stop_count += 1
                if self.stop_count >= self.stop_frames:
                    self.saw_stop_light = True
            else:
                self.stop_count = 0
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
            if self.visual_brake and 1.6 <= path_m < self.brake_at_m:
                self.stripe_count = self.stripe_count + 1 if brake_stripes(frame) else 0
                self.slow_approach |= self.stripe_count >= 2
            if path_m < self.brake_at_m:
                cap = .07 if self.slow_approach or (self.visual_brake and
                           path_m >= self.brake_at_m - .24) else self.sprint_mps
                return self.stage, min(cap, self.sprint_mps), False
            self.stage = 'brake_hold'

        if self.stage == 'brake_hold':
            if abs(speed_mps) > 0.01:
                self.stationary_since = None
            elif self.stationary_since is None or abs(path_m - self.stationary_at) > 0.005:
                self.stationary_since = now_s
                self.stationary_at = path_m
            elif now_s - self.stationary_since >= 1.5:
                self.stage = 'brake_complete' if self.zone_start_m <= path_m <= self.zone_end_m else 'brake_missed'
        return self.stage, 0.0, self.stage in ('brake_complete', 'brake_missed')


def track_light(frame, side='left'):
    """Robocar 10: search beside the lane, reject ambiguous lights.

    side: 'left' (аудитория 412 и мир симулятора), 'right' (так написано в регламенте)
    или 'both'. Зоны поиска зеркальны. Логика старта прежняя: сначала запрещающий
    сигнал в одном месте, потом зелёный там же.
    """
    if side == 'both':
        red_l, green_l = track_light(frame, 'left')
        red_r, green_r = track_light(frame, 'right')
        return red_l + red_r, green_l + green_r
    height, width = frame.shape[:2]
    x0, x1 = int(.055*width), int(.385*width)
    if side == 'right':
        x0, x1 = width - x1, width - x0
    y0, y1 = int(.26*height), int(.55*height)
    hsv = cv2.cvtColor(frame[y0:y1,x0:x1], cv2.COLOR_BGR2HSV)
    stop = cv2.bitwise_or(cv2.inRange(hsv,(0,100,105),(37,255,255)),
                          cv2.inRange(hsv,(166,100,105),(179,255,255)))
    green = cv2.inRange(hsv,(43,82,95),(92,255,255))
    def lamps(mask):
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)))
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h = cv2.boundingRect(c)
            if not (4 <= w <= 26 and 4 <= h <= 26 and .6 <= w/h <= 1.65 and cv2.contourArea(c)>=.24*w*h):
                continue
            # A bright LED must be surrounded by its dark housing.
            cx,cy = x+w//2,y+h//2
            patch = hsv[max(0,cy-h):cy+h+1,max(0,cx-w):cx+w+1,2]
            if (patch<105).mean() >= .40 and hsv[y:y+h,x:x+w,2].max() >= 170:
                yield (cx+x0,cy+y0)
    # The small stop LED on No.10 clips to white, leaving only a red halo.
    # Require a compact bright core and a dark housing, rejecting distant faces.
    red = []
    bright = cv2.inRange(hsv, (0,0,180),(179,255,255))
    for c in cv2.findContours(bright,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if not (2 <= w <= 19 and 2 <= h <= 19 and .45 <= w/h <= 2):
            continue
        cx,cy = x+w//2,y+h//2
        if cx < 10 or cy < 10 or cx+10 >= hsv.shape[1] or cy+10 >= hsv.shape[0]:
            continue
        housing = hsv[cy-10:cy+11,cx-10:cx+11,2]
        halo = hsv[cy-5:cy+6,cx-5:cx+6]
        warm = ((halo[:,:,0]<=36)|(halo[:,:,0]>=165)) & (halo[:,:,1]>=65) & (halo[:,:,2]>=105)
        if (housing < 110).mean() >= .57 and warm.sum() >= 5:
            red.append((cx+x0,cy+y0))
    lit = list(lamps(green))
    # A clipped green core can open a gap in its colour contour. Only restore
    # an isolated compact halo, with colour on opposite sides and a dark housing.
    if not lit:
        clipped = cv2.inRange(hsv, (0,0,230),(179,95,255))
        for c in cv2.findContours(clipped,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h = cv2.boundingRect(c)
            if not (2 <= w <= 6 and 2 <= h <= 6 and cv2.contourArea(c) >= 2):
                continue
            cx, cy = x+w//2, y+h//2
            if not (10 <= cx < hsv.shape[1]-10 and 10 <= cy < hsv.shape[0]-10):
                continue
            housing = hsv[cy-10:cy+11,cx-10:cx+11,2]
            ring = green[cy-5:cy+6,cx-5:cx+6] > 0
            if ((housing<105).mean() >= .65 and 12 <= ring.sum() <= 45
                    and ring[:4].sum() >= 2 and ring[7:].sum() >= 2
                    and ring[:,:4].sum() >= 2 and ring[:,7:].sum() >= 2
                    and not stop[cy-5:cy+6,cx-5:cx+6].any()):
                lit.append((cx+x0,cy+y0))
    return red, lit

