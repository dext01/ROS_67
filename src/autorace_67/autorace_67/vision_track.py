"""Glare-proof road-corridor, stripes, traffic light, parking, gate & finish vision for Robot 00."""

import math
import cv2
import numpy as np


def detect_stripes(bgr, cfg):
    """Require two separated transverse yellow bars in adjacent columns."""
    x0, y0, x1, y1 = cfg["stripes_roi"]
    shift = cfg.get("stripes_vertical_shift_px", 0)
    top, bottom = max(0,y0-shift), min(len(bgr),y1+shift)
    hsv = cv2.cvtColor(bgr[top:bottom,x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (14,65,105), (38,255,255)) > 0
    # Keep the original window statistics for steering suppression.
    best = (0.,0)
    for y in (y0, top, bottom-(y1-y0)):
        patch = mask[y-top:y-top+y1-y0]
        best = max(best, (float(patch.mean()), int((patch.sum(1)>=18).sum())))
    frac, rows = best
    if frac < cfg["stripes_min_frac"] or rows < cfg["stripes_min_rows"]:
        return False, frac, rows
    # A side stripe cuts each narrow column once. Require the same pair
    # in three neighbouring columns, allowing for roll and perspective.
    # Suppress the brown road surface beneath the yellow paint.
    bright = mask & (hsv[:,:,2] >= 165) & (hsv[:,:,1] >= 74)
    return _bar_pair(bright) or _bar_pair(mask), frac, rows


def _bar_pair(mask):
    columns = []
    for part in np.array_split(mask, 7, axis=1):
        active = part.mean(axis=1) >= .53
        runs = np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
        columns.append([(a,b) for a,b in runs if 2 <= b-a <= 40])
    for i in range(1,6):
        matched = []
        for a,b in columns[i]:
            mid = (a+b)/2
            if all(any(abs((c+d)/2-mid) <= 5 for c,d in col)
                   for col in (columns[i-1],columns[i+1])):
                if any(a-end >= 4 and 10 <= mid-center <= 105
                       for end,center in matched):
                    return True
                matched.append((b,mid))
    return False


def start_corridor(bgr):
    """Validate the start straight independently of the dark-floor mask."""
    roi = bgr[200:341:5]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (10,45,125), (38,255,255))
    white = cv2.inRange(hsv, (0,0,160), (179,82,255))
    def slope(mask, side):
        points = []
        for i,row in enumerate(mask):
            edges = np.flatnonzero(np.diff(np.r_[False,row>0,False])).reshape(-1,2)
            for a,b in edges:
                if not 5 <= b-a <= 50 or not 5 <= a < b <= 635:
                    continue
                x = (a+b)//2
                if side*(x-320) < 30:
                    continue
                outside = roi[i,b:b+5,2] if side>0 else roi[i,a-5:a,2]
                if np.median(outside) >= 158:
                    continue
                if any(2 <= i-j <= 6 and 5*(i-j) <= side*(x-u) <= 35*(i-j)
                       for j,u in points):
                    return True
                points.append((i,x))
        return False
    return slope(yellow,-1) and slope(white,1)


def detect_green(bgr, cfg):
    """Detect green LED in traffic light ROI."""
    x0, y0, x1, y1 = cfg["light_roi"]
    patch = bgr[y0:y1, x0:x1]
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    mask = (
        (g > cfg["green_min_g"])
        & (g - r > cfg["green_diff_r"])
        & (g - b > cfg["green_diff_b"])
    )
    n = int(np.count_nonzero(mask))
    return n >= cfg["green_min_pixels"], n


def detect_blue_parking(bgr, cfg):
    """Detect bright blue parking bay paint on the left side of the road."""
    x0, y0, x1, y1 = cfg["park_blue_roi"]
    patch = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    b = patch[:, :, 0].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    bm = (
        (b - r >= 48)
        & (b >= 115)
        & (hsv[:, :, 0] >= 98)
        & (hsv[:, :, 0] <= 125)
        & (hsv[:, :, 1] >= 100)
    )
    frac = float(np.count_nonzero(bm)) / float(bm.size)
    return frac >= cfg["park_blue_min_frac"], frac


def detect_white_stopline(bgr, cfg):
    """Detect transverse white stop-line across center of the 40 cm gate lane."""
    x0, y0, x1, y1 = cfg["gate_stopline_roi"]
    patch = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Bright low-saturation white pixels
    wm = (hsv[:, :, 2] >= 182) & (hsv[:, :, 1] <= 55)
    # Do not sum separated checkerboard squares or count a bright box.
    # Bridge only narrow gaps such as the debug centerline.
    joined = cv2.morphologyEx(wm.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((1,5),np.uint8))
    joined = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1,95),np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    rows = 0
    for x,y,w,h,area in stats[1:]:
        if w < 100 or h < 4 or w < 4*h or x > 110 or x+w < 130:
            continue
        if area < .40*w*h:
            continue
        region = joined[y:y+h,x:x+w]
        if np.max(region.sum(axis=1)) < 100:
            continue
        surround = bgr[y0+y-5:y0+y+h+5, x0+x:x0+x+w,2]
        if min(np.median(surround[:4]), np.median(surround[-4:])) >= 158:
            continue
        rows = max(rows, int((region.sum(axis=1) >= 75).sum()))
    frac = float(wm.mean())
    return rows >= 4 and frac >= .04, frac, rows


def detect_gate_bar(bgr, cfg):
    """Count saturated red/orange pixels of the barrier gate arm in front of the robot."""
    x0, y0, x1, y1 = cfg["gate_red_roi"]
    patch = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    rm = (
        ((h <= 12) | (h >= 166))
        & (s >= 100)
        & (v >= 85)
        & (r - g >= 40)
        & (r - b >= 40)
    )
    red_px = int(np.count_nonzero(rm))
    # Also check how widely spread horizontally across center the red bar is
    col_hits = int(np.count_nonzero(np.count_nonzero(rm, axis=0) >= 2))
    return red_px, col_hits


def detect_finish_line(bgr, cfg):
    """Forward distance from drive axle to the seam between the two checker rows."""
    x0, y0, x1, y1 = cfg["finish_roi"]
    gray = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    white = cv2.inRange(gray, cfg["finish_white_min"], 255)
    # Break diagonal contacts between neighbouring white tiles.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    mask = cv2.erode(white, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (x <= 4 or y <= 2 or x+w >= mask.shape[1]-4 or y+h >= mask.shape[0]-2
                or not (19 <= w <= 128 and 3 <= h <= 64)
                or cv2.contourArea(contour) < .48*w*h):
            continue
        # A bounding box inflates the height if the car approaches at an angle.
        mid = x + w//2
        y -= 2
        column = np.flatnonzero(white[y:y+h+4, mid])
        if len(column) < 6:
            continue
        cells.append((mid, y + (column[0]+column[-1])*.5, len(column)))
    cells.sort()
    estimates = []
    for i in range(len(cells)-3):
        x, y, h = np.array(cells[i:i+4]).T
        if not x[0] < cfg["target_x"]-x0 < x[-1]:
            continue
        # Two cells in each row, with alternating near/far centres.
        dx, dy = np.diff(x), np.diff(y)
        if (min(dx) < .55*max(dx) or min(dx) < 24 or max(dx) > 108
                or dy[0]*dy[1] >= 0 or dy[1]*dy[2] >= 0):
            continue
        gaps = .5 * (h[1:] + h[:-1])
        if np.any(np.abs(np.abs(dy) - gaps) > .6 * gaps):
            continue
        # Two 53 x 36 mm rows. The alternating difference cancels the
        # slope of the seam. The pitch / height ratio removes focal length.
        pitch_px = (x[2]-x[0]+x[3]-x[1]) / 4
        band_px = abs(dy[0] - 2*dy[1] + dy[2]) / 2
        half_depth, width, height = .036, .053, .103
        ratio = pitch_px * 2*half_depth*height / (width*band_px)
        depth = .5 * (ratio + np.hypot(ratio, 2*half_depth))
        # Recover horizontal range at the optical axis without assuming
        # a fixed camera tilt. The lens is 65 mm ahead of the axle.
        vertical = (y0 + y.mean() - bgr.shape[0]/2) * width / pitch_px
        forward_sq = depth**2 + vertical**2 - height**2
        if forward_sq <= 0:
            continue
        distance = .065 + np.sqrt(forward_sq)
        if .20 <= distance <= .37:
            estimates.append(distance)
    return float(np.median(estimates)) if estimates else None


def _straight_tapes(hsv, red, target, threshold):
    """Match the two painted edges in the same row, across several depths."""
    samples = []
    for y in (235, 240, 245, 248, 250, 252, 255, 260, 265, 270, 275, 280):
        h, s, v = hsv[y].T
        yellow = (h >= 10) & (h <= 38) & (s >= 45) & (v >= 130)
        if yellow[:int(target)].sum() > 65:  # brake bars across the road
            continue
        white = (s < 78) & (v > 160) & (red[y] >= threshold)
        def runs(mask):
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)
                    if 5 <= b-a <= 40]
        for a, left in runs(yellow):
            if left > target or a < 4 or np.median(red[y,a-4:a]) >= threshold:
                continue
            for right, b in runs(white):
                if right < target or b+5 > len(h) or np.median(red[y,b:b+5]) >= threshold:
                    continue
                width = right-left
                if not 4.8*(y-205) <= width <= 9*(y-190):
                    continue
                if np.mean(red[y,left+5:right-5] < threshold) < 0.88:
                    continue
                samples.append((y, left, right))
    # A perspective corridor expands towards the camera. Require agreement
    # across depths, including when a far row intersects another lane.
    best = []
    for y, l, r in samples:
        group = [(y,l,r)]
        for yy, ll, rr in samples:
            py, pl, pr = group[-1]
            dy = yy-py
            if dy > 0 and dy <= pl-ll <= 7*dy and dy <= rr-pr <= 7*dy:
                group.append((yy,ll,rr))
        if len(group) > len(best):
            best = group
    if len(best) < 3 or best[-1][0] - best[0][0] < 5:
        return None
    centers = [((l+r)//2,y) for y,l,r in best]
    center = float(np.median([x for x,y in centers]))
    return ((target-center)/320., [(l,y) for y,l,r in best],
            [(r,y) for y,l,r in best], centers)


def detect_lane_road(bgr, cfg, straight_mode=False, lane_scale=1.0, exclude_blue=False, row_offset=0, _allow_fallback=True):
    """Bottom-up connected road-corridor tracker using Red-channel road mask + boundary checks."""
    red = bgr[:, :, 2]
    blue = bgr[:, :, 0]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    rows = [290, 275, 260] if straight_mode else [370, 350, 330, 310, 290, 275, 260]
    row_shift = int(cfg.get("row_shift_px", 0))
    target_x = float(cfg["target_x"])
    r_thresh = int(cfg["road_red_max"])

    if straight_mode and not exclude_blue and cfg.get("paired_straight", True):
        pair = _straight_tapes(hsv, red, target_x, r_thresh)
        if pair is not None:
            return pair

    cx = target_x
    prev_interval = None
    prev_y = None

    pts_l = []
    pts_r = []
    pts_c = []
    weighted_c = []
    weights = []
    kernel = np.ones(5, dtype=np.float32) / 5.0

    for base_y in rows:
        y = base_y + row_shift + row_offset
        if not (0 <= y < bgr.shape[0]):
            continue
        hw = (186.0 + 3.63 * (base_y + row_offset - 260.0)) * lane_scale
        r_smooth = np.convolve(red[y].astype(np.float32), kernel, mode="same")
        rh = hsv[y]
        ym = (rh[:, 0] >= 14) & (rh[:, 0] <= 38) & (rh[:, 1] >= 70) & (rh[:, 2] >= 115)
        if int(np.count_nonzero(ym)) > 65:
            road_mask = (r_smooth < r_thresh) | ym
        else:
            road_mask = (r_smooth < r_thresh) & (~ym)

        if exclude_blue:
            bm = (
                (blue[y].astype(np.int16) - red[y].astype(np.int16) >= 32)
                & (blue[y] >= 95)
                & (rh[:, 0] >= 95)
                & (rh[:, 0] <= 130)
                & (rh[:, 1] >= 70)
            )
            road_mask = road_mask & (~bm)

        padded = np.r_[False, road_mask, False]
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]

        candidates = []
        for s_idx, e_idx in zip(starts, ends):
            w_run = int(e_idx - s_idx)
            if w_run < 34:
                continue
            l_edge = int(s_idx)
            r_edge = int(e_idx - 1)
            if prev_interval is not None:
                ov_l = max(l_edge, prev_interval[0])
                ov_r = min(r_edge, prev_interval[1])
                if ov_r - ov_l < 18:
                    continue
                if not straight_mode and prev_y is not None:
                    ymid = (prev_y + y) // 2
                    xmid = (ov_l + ov_r) // 2
                    patch_r = float(np.mean(red[ymid, max(0, xmid - 8):min(640, xmid + 9)]))
                    if patch_r >= r_thresh:
                        continue
            mid = 0.5 * (l_edge + r_edge)
            candidates.append((abs(mid - cx), l_edge, r_edge))

        if not candidates:
            if not straight_mode and prev_interval is not None:
                break
            continue

        candidates.sort(key=lambda t: t[0])
        _, l_edge, r_edge = candidates[0]
        prev_interval = (l_edge, r_edge)
        prev_y = y

        has_l = l_edge > 8
        has_r = r_edge < 631

        row_c = None
        if has_l and has_r:
            row_c = 0.5 * (l_edge + r_edge)
            pts_l.append((l_edge, y))
            pts_r.append((r_edge, y))
        elif has_l:
            row_c = float(l_edge) + hw
            pts_l.append((l_edge, y))
        elif has_r:
            row_c = float(r_edge) - hw
            pts_r.append((r_edge, y))

        if row_c is not None:
            cx = 0.65 * row_c + 0.35 * cx
            pts_c.append((int(round(row_c)), y))
            w_row = 1.35 if 270 <= base_y + row_offset <= 335 else 1.0
            weighted_c.append(row_c * w_row)
            weights.append(w_row)

    if not weights:
        if _allow_fallback and row_shift != 0:
            return detect_lane_road(
                bgr, {**cfg, "row_shift_px": 0},
                straight_mode=straight_mode, lane_scale=lane_scale,
                exclude_blue=exclude_blue, row_offset=row_offset,
                _allow_fallback=False,
            )
        return None, pts_l, pts_r, pts_c

    center = sum(weighted_c) / sum(weights)
    err = (target_x - center) / 320.0
    return err, pts_l, pts_r, pts_c


def annotate_frame(bgr, cfg, info, pts_l, pts_r, pts_c):
    """Draw lightweight telemetry and vision overlays onto a 640x480 copy."""
    vis = bgr.copy()
    tx = int(round(cfg["target_x"]))
    cv2.line(vis, (tx, 240), (tx, 479), (255, 255, 255), 1)
    sx0, sy0, sx1, sy1 = cfg["stripes_roi"]
    cv2.rectangle(vis, (sx0, sy0), (sx1, sy1), (0, 230, 230), 1)
    lx0, ly0, lx1, ly1 = cfg["light_roi"]
    cv2.rectangle(vis, (lx0, ly0), (lx1, ly1), (0, 180, 0), 1)

    stage = info.get("stage", "")
    if "GATE" in stage:
        gx0, gy0, gx1, gy1 = cfg["gate_red_roi"]
        cv2.rectangle(vis, (gx0, gy0), (gx1, gy1), (0, 60, 255), 1)
    elif "PARK" in stage:
        px0, py0, px1, py1 = cfg["park_blue_roi"]
        cv2.rectangle(vis, (px0, py0), (px1, py1), (255, 140, 0), 1)

    for x, y in pts_l:
        cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)
    for x, y in pts_r:
        cv2.circle(vis, (x, y), 5, (255, 255, 0), -1)
    for x, y in pts_c:
        cv2.circle(vis, (max(2, min(637, x)), y), 5, (0, 0, 255), -1)

    cv2.rectangle(vis, (0, 0), (640, 52), (20, 20, 20), -1)
    extra = info.get("extra", "")
    line1 = f"{stage} | t={info['t']:.1f}s d={info['dist']:.2f}m yaw={info['yaw_deg']:+.0f}d"
    line2 = (
        f"err={info['err']:+.3f} v={info['v']:+.3f} w={info['w']:+.3f} "
        f"fr={info['front']:.2f}m {extra}"
    )
    cv2.putText(vis, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(vis, line2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def curve_consensus(frame, cfg, lane_scale):
    """Use only the current frame. No steering from a stale or missing lane."""
    main = detect_lane_road(frame, cfg, lane_scale=lane_scale)
    if main[0] is None:
        return main, False
    trials = [main]
    for dy in (-6, 6):
        result = detect_lane_road(frame, cfg, lane_scale=lane_scale, row_offset=dy)
        if result[0] is not None:
            trials.append(result)
    if len(trials) != 3:
        return main, False
    trials.sort(key=lambda result: result[0])
    stable = trials[-1][0]-trials[0][0] <= .12 and all(len(t[3]) >= 2 for t in trials)
    return trials[1], stable


def finish_on_bend(bgr, cfg, yaw):
    """Longitudinal distance to the seam in the lane frame, in metres.

    Rectify a strip of ground at 3 mm per pixel. Adjacent 53 mm tiles have
    opposite polarity across two 36 mm rows. Require four alternating tiles
    on visible ground and strong contrast in both rows.
    """
    if bgr.shape[:2] != (480, 640) or not np.isfinite(yaw) or abs(yaw) > .85:
        return None
    f = cfg.get("finish_focal_px", 215.)
    pitch = math.atan((240. - cfg.get("finish_horizon_px", 195.)) / f)
    ct, st = math.cos(pitch), math.sin(pitch)
    c, s = math.cos(yaw), math.sin(yaw)
    # Camera centre is 65 mm ahead, 5.67 mm right and 103 mm above the floor.
    forward = np.array([.003*c, .003*s, .120*c - .36*s - .065])
    right = np.array([.003*s, -.003*c, .120*s + .36*c - .00567])
    z = np.array([0., 0., .103])
    depth = ct*forward + st*z
    H = np.array([320*depth + f*right, 240*depth + f*(ct*z - st*forward), depth])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    patch = cv2.warpPerspective(gray, H, (121, 241),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # Each column is one distance along the road. Check the two half-rows
    # at three depths to exclude tape, glare spots and the image boundary.
    lo = np.minimum.reduce([patch[:, 12-d:109-d] for d in (3, 6, 9)])
    hi = np.minimum.reduce([patch[:, 12+d:109+d] for d in (3, 6, 9)])
    ok = ((lo > 25) & (hi > 25) & (np.maximum(lo, hi) >= cfg["finish_white_min"]))
    diff = (hi.astype(np.float32) - lo) * ok
    # Robust against a bright tile next to an invalid pixel at the edge.
    diff = cv2.blur(diff, (1, 9))
    a, b, d, e = (diff[k:k+187] for k in (0, 18, 36, 54))
    score = np.maximum(np.minimum.reduce([a, -b, d, -e]),
                       np.minimum.reduce([-a, b, -d, e])).max(axis=0)
    # Rank candidates by contrast across the actual tile boundary.
    cross = np.abs(patch[:, 14:111].astype(float) - patch[:, 10:107])
    score += np.minimum(25., np.mean(cross, axis=0))
    k = int(np.argmax(score))
    if score[k] < 69. or k < 6 or k > 90:
        return None
    return .120 + .003 * (12 + k)

