"""Measure parking paint in the local road frame (east along road, north into bay)."""
import math
import cv2
import numpy as np


def floor(frame, east, north, yaw, focal, horizon, lens=(), with_visibility=False, with_entrance=False, with_marker=False):
    """Sample the ground relative to the driven axle. Return blue and white masks."""
    c, s = math.cos(yaw), math.sin(yaw)
    forward = c*east + s*north - .065
    right = s*east - c*north - .00567
    if lens:
        height, cx, cy, camera_yaw, roll, k1, k2 = lens
        ca, sa = math.cos(camera_yaw), math.sin(camera_yaw)
        forward, right = ca*forward + sa*right, ca*right - sa*forward
        pitch = math.atan((cy-horizon)/focal)
        cp, sp = math.cos(pitch), math.sin(pitch)
        z = np.maximum(.025, cp*forward + height*sp)
        x, y = right/z, (height*cp - forward*sp)/z
        r2 = x*x + y*y
        # Inverse division model fitted on start-board corners. Mask unobservable
        # rays instead of letting the radial polynomial fold them back into view.
        scale = focal/(1.+r2*(k1+k2*r2))
        cr, sr = math.cos(roll), math.sin(roll)
        u = np.where((r2 < 4.) & (forward > 0.), cx+scale*(cr*x-sr*y), -1.)
        v = cy + scale*(sr*x+cr*y)
    else:
        pitch = math.atan((240.-horizon)/focal)
        cp, sp = math.cos(pitch), math.sin(pitch)
        z = np.maximum(.025, cp*forward + .103*sp)
        u = 320. + focal*right/z
        v = 240. + focal*(.103*cp - forward*sp)/z
    data = cv2.remap(frame, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    h, sat, val = cv2.split(cv2.cvtColor(data, cv2.COLOR_BGR2HSV))
    b,g,r = cv2.split(data.astype(np.int16))
    blue = ((h >= 91) & (h <= 143) & (sat >= 53) & (val >= 70)
            & (b-r >= 22) & (b-g >= 7))
    if with_marker:
        vivid = blue & (sat >= 85) & (b-r >= 50) & (b-g >= 18)
        dash = (h >= 10) & (h <= 38) & (sat >= 49) & (val >= 125)
        asphalt = (val < 155) & (val > 35) & (sat < 100)
        return vivid, (val >= 155) & (sat <= 53), dash, asphalt
    white = (val >= 134) & (sat <= 53) & ~blue
    if with_visibility:
        visible = (u >= 1.) & (u < frame.shape[1]-1) & (v >= 1.) & (v < frame.shape[0]-1)
        if with_entrance:
            # A cool reflection from the blue wall can tint the grey asphalt.
            # Only the entrance needs this higher chroma. Preserve thin paint.
            vivid = blue & (sat >= 85) & (b-r >= 50) & (b-g >= 18)
            return blue, white, visible, vivid
        return blue, white, visible
    return blue, white


def road_marker(frame, yaw, focal, horizon, lens):
    """Short white extension of the divider beside a yellow dash on No. 10."""
    if not isinstance(frame, np.ndarray) or frame.shape != (480, 640, 3):
        return None
    # Project to the ground in 5 mm cells in the same frame as divider().
    fwd = np.arange(.225, 1.01, .005, dtype=np.float32)
    side = np.arange(.06, .625, .005, dtype=np.float32)
    blue, white, yellow, asphalt = floor(
        frame, fwd[None, :], side[:, None], yaw, focal, horizon, lens, with_marker=True)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        white[:64, 10:-10].astype(np.uint8), connectivity=8)
    candidates = []
    for k in range(1, n):
        _, start, w, h, area = stats[k]
        end = start + h
        if (not 13 <= h <= 31 or w > 20 or start < 5
                or not 24 <= end <= 61 or area < 32):
            continue
        # Exclude the junction with yellow when finding the white centre.
        rows, cols = np.nonzero(labels == k)
        j = 10 + int(np.median(cols[rows < end-4]))
        if j < 16 or j+16 >= len(fwd):
            continue
        dash = yellow[end-6:end+6, j-10:j+5]
        bay = blue[end+10:end+44, j-16:j+17]
        # The bar is flanked by asphalt, followed by yellow and blue.
        if (dash.sum() < 16 or bay.mean() < .19
                or asphalt[start:end-6, j-13:j-9].mean() < .60
                or asphalt[start:end-6, j+9:j+13].mean() < .60):
            continue
        candidates.append(float(fwd[j]))
    return candidates[0] if len(candidates) == 1 else None


def divider(frame, yaw, focal, horizon, lens=()):
    # White stripe between two blue areas. Require evidence along the stripe
    # over several cm, not a single white reflection or a box face.
    fwd = np.arange(.245, 1.01, .005, dtype=np.float32)
    side = np.arange(.34, .805, .01, dtype=np.float32)
    blue, white = floor(frame,fwd[None,:],side[:,None],yaw,focal,horizon,lens)
    inside = white[:,10:-10] & blue[:,:-20] & blue[:,20:]
    count = inside.sum(axis=0)
    if count.max() < 5:
        return None
    peaks = fwd[10:-10][count >= max(5,.50*count.max())]
    if np.ptp(peaks) > .065:
        return None
    return float(np.median(peaks))


def back_paint(blue, white, b, mid, distance, focal, height):
    """Confirm the far stripe even when one image row spans several cm."""
    stripe = slice(mid-16, mid+17)
    if b+6 >= len(white):
        return False
    if white[b+1:b+7, stripe].mean() >= .45:
        return True
    # Ground distance represented by a pixel is approximately d²/(f*h).
    # Only bridge a mixed blue/white edge. Never bridge a dark or unknown gap.
    extra = min(8, int(math.ceil(distance**2/(.005*focal*height))))
    stop = b+7+extra
    if distance < .62 or stop > len(white):
        return False
    region = (slice(b+1, stop), stripe)
    return (np.min((blue[region] | white[region]).mean(axis=1)) >= .85
            and white[stop-4:stop, stripe].mean() >= .80)


def entrance_edge(vivid, visible, mid, depth, a, b):
    """Locate the transition from visible pavement to saturated blue across the bay."""
    stripe = slice(mid-15, mid+16)
    fraction = vivid[:, stripe].mean(axis=1)
    # Require a broad patch on both sides of the edge, close to the start
    # of the continuous blue interior. A cropped entrance is not a boundary.
    for i in range(max(7, a-3), min(a+16, b-7)):
        if depth[i] > .44:
            break
        if (visible[i-7:i+8, stripe].all() and fraction[i] >= .50
                and fraction[i-7:i-3].mean() < .20 and fraction[i+3:i+8].mean() > .80):
            return float(depth[i])
    return None


def side_axis(blue, white, visible, lateral, depth, mid, left, right, bay_width, corner):
    '''One visible inside edge of a known bay. Reject inconsistent opposite edges.'''
    candidates = []
    rows = np.arange(len(depth))
    for sign, edge in ((-1, left), (1, right)):
        # Require white immediately outside a continuous band of blue.
        # Padding beyond the image is never paint.
        outside = np.clip(edge + sign, 0, len(lateral)-1)
        inside = np.clip(edge - 6*sign, 0, len(lateral)-1)
        offset = lateral[edge] - sign*bay_width/2
        valid = ((depth > .14) & (depth < .84) & (abs(offset) < .115)
                 & visible[rows, outside] & (white[rows, edge] | white[rows, outside])
                 & blue[rows, inside] & (blue[:, mid-18:mid+19].mean(axis=1) >= .84))
        idx = np.flatnonzero(valid)
        if idx.size < 4:
            continue
        band = max(np.split(idx, np.flatnonzero(np.diff(idx) > 2)+1), key=len)
        # The lens clips one side sooner. A short edge may only track
        # an already locked bay at a freshly measured far corner.
        if len(band) < 14 and (len(band) < 4 or corner is None
                               or abs(depth[band[-1]]-corner) > .025):
            continue
        values = offset[band]
        if np.ptp(values) > .045:
            return None, None
        candidates.append((float(np.median(values)), 'left' if sign < 0 else 'right'))
    if len(candidates) == 1:
        return candidates[0]
    # Two visible sides must pass the usual width and simultaneous-row tests.
    return None, None


def transverse_end(blue, white, visible, lateral, depth, centre):
    '''Recover a crosswise blue-to-white transition on either side of a glare streak.'''
    edges = []
    for sign in (-1., 1.):
        band = abs(lateral - centre - sign*.115) <= .035
        # Six 5-mm rows of blue then six of white, without gaps or padding.
        before = np.convolve((blue[:, band] & visible[:, band]).mean(axis=1),
                             np.ones(6)/6, mode='valid')
        after = np.convolve((white[:, band] & visible[:, band]).mean(axis=1),
                            np.ones(6)/6, mode='valid')
        idx = np.flatnonzero((before[:-6] >= .80) & (after[6:] >= .80)) + 6
        if not idx.size or np.ptp(depth[idx]) > .035:
            return None
        edges.append(float(np.median(depth[idx])))
    if abs(edges[0]-edges[1]) > .035:
        return None
    return sum(edges)/2


def borders(frame, yaw, focal, horizon, lens=(), *, bay_width=None, tracked_back=None):
    """Centre and width across the bay, entrance and back edge in metres from axle."""
    lateral = np.arange(-.43,.431,.005,dtype=np.float32)
    depth = np.arange(.125,1.10,.005,dtype=np.float32)
    blue, white, visible, vivid = floor(frame, lateral[None,:], depth[:,None], yaw, focal,
                                        horizon, lens, with_visibility=True, with_entrance=True)
    # A run through the centre must have a white border on both sides.
    mid = len(lateral)//2
    core = blue[:,mid-18:mid+19].mean(axis=1) >= .84
    left = mid - np.argmax(~blue[:,:mid+1][:,::-1],axis=1)
    right = mid + np.argmax(~blue[:,mid:],axis=1)
    rows = np.arange(len(depth))
    width = lateral[right]-lateral[left]
    pale = cv2.dilate(white.astype(np.uint8), np.ones((1,9),np.uint8))
    valid = (core & (width >= .43) & (width <= .605)
             & (pale[rows,left]>0) & (pale[rows,right]>0)
             & (depth>.22) & (depth<.80))
    centre = span = None
    if valid.sum() >= 4:
        offsets = (lateral[left[valid]]+lateral[right[valid]])/2
        if np.percentile(offsets,90)-np.percentile(offsets,10) < .07:
            centre = float(np.median(offsets))
            span = float(np.median(width[valid]))
    # The central strip is continuous from the entrance to the back line.
    start = end = None
    idx = np.flatnonzero(core)
    if idx.size:
        region = max(np.split(idx,np.flatnonzero(np.diff(idx)>2)+1), key=len)
        a,b = region[0],region[-1]
        if b-a >= 19:
            # Black padding outside the lens is not the road at the entrance.
            if lens:
                start = entrance_edge(vivid, visible, mid, depth, a, b)
            elif (a >= 5 and depth[a] <= .44 and visible[a-5:a+1,mid-10:mid+11].all()
                    and blue[a-5:a-2,mid-10:mid+11].mean()<.25):
                start = float(depth[a])
            if back_paint(blue, white, b, mid, depth[b], focal, lens[0] if lens else .103):
                end = float(depth[b])
    # Near the back line the lower edges leave the field of view. A shorter
    # sample is meaningful only if it ends at the two visible rear corners.
    if valid.sum() < 14 and (end is None or end > .39 or not valid.any()
                             or abs(depth[valid][-1]-end) > .025):
        centre = span = None
    if bay_width is None:
        return centre,span,start,end
    side = 'both' if centre is not None else None
    if centre is not None and abs(span-bay_width) > .065:
        return None, None, None, None, None, None
    if centre is None and valid.sum() < 14:
        # A second, visibly painted boundary at the wrong spacing is a
        # contradiction, not a reason to extrapolate from the better edge.
        # A glare streak through the centre cannot be a side of this bay.
        paired = (core & (depth > .14) & (depth < .84)
                  & (lateral[left] < -.11) & (lateral[right] > .11)
                  & white[rows, left] & white[rows, right])
        if np.count_nonzero(paired & (abs(width-bay_width) > .065)) >= 8:
            return None, None, None, None, None, None
        corner = None
        if (tracked_back is not None and end is not None and end <= .39
                and abs(end-tracked_back) < .035):
            corner = end
        centre, side = side_axis(blue, white, visible, lateral, depth, mid, left, right,
                                 bay_width, corner)
        if centre is not None:
            span = bay_width
    source = 'centre' if end is not None else None
    if centre is not None:
        # Keep both 7 cm bands within the selected bay. Prefer a fixed
        # image sample near the middle so a shifting centre cannot pull
        # the left stripe into the long reflection seen on No. 10.
        anchor = float(np.clip(0., centre-.06, centre+.06))
        across = transverse_end(blue, white, visible, lateral, depth, anchor)
        if across is not None:
            # A narrow white reflection splits the middle, but the two
            # flanking strips still show the true transverse back edge.
            end, source = across, 'flanks'
    return centre, span, start, end, side, source


def stationary_divider(positions, estimates):
    """A fixed floor line must not follow the car when the assumed pitch is wrong."""
    if len(positions) < 3 or positions[-1]-positions[0] < .08:
        return False
    x = np.asarray(positions)
    y = np.asarray(estimates)
    # Reject biased projections even when many near-identical adjacent frames agree.
    centred = x - np.mean(x)
    slope = (centred @ (y - np.mean(y))) / (centred @ centred)
    return abs(slope) <= .23 and np.ptp(y) <= .045


def stable(samples, min_count=3, tolerance=.03):
    if len(samples)<min_count:
        return None
    values = np.asarray(samples[-9:])
    middle = float(np.median(values))
    close = values[np.abs(values-middle)<=tolerance]
    if len(close)<max(min_count,.7*len(values)):
        return None
    return float(np.median(close))

