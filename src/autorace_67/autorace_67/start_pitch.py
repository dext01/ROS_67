"""Passive estimate of pitch at a standstill from convergence of the two lane tapes."""
from collections import deque
import math

import cv2
import numpy as np


def _line(mask, row0, side, cfg):
    """Fit x = m*(v - horizon) + b after inverting the measured lens and roll."""
    h, cx, cy, yaw, roll, k1, k2 = cfg['park_lens']
    f, base = cfg['park_focal_px'], cfg['park_horizon_px']
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    a = np.pad(mask > 0, ((0, 0), (1, 1)))
    rows, lo = np.nonzero(a[:, 1:] & ~a[:, :-1])
    _, hi = np.nonzero(a[:, :-1] & ~a[:, 1:])
    span = hi - lo
    rows = rows + row0
    inside = (lo if side > 0 else hi) - .5
    centre = cx - f*math.tan(yaw)
    use = ((span >= 3) & (span <= 37) & (lo >= 3) & (hi < 638)
           & (side*(inside-centre) > 25)
           & (abs(inside-centre-side*.325/h*(rows-base)) < 80))
    if not 32 <= use.sum() <= 140:
        return None
    # Estimate using both the inner edges and the centre lines. A reflection
    # that broadens just one end of a tape can bias the two fits differently.
    u = inside[use][None, :] + np.array([[0.], [side*.5]])*span[use]
    x, y = (u-cx)/f, (rows[use]-cy)/f
    r2 = x*x + y*y
    scale = np.ones_like(x)
    for _ in range(12):
        r = r2*scale**2
        scale = 1 + r*(k1+k2*r)
    cr, sr = math.cos(roll), math.sin(roll)
    xs = f*scale*(cr*x+sr*y)
    ys = f*scale*(cr*y-sr*x) + cy-base
    # Bounded deterministic consensus on well-separated tape centres.
    xx, yy = xs[1], ys[1]
    i, j = np.nonzero(yy[None, :] - yy[:, None] >= 28.)
    if not len(i):
        return None
    stride = max(1, len(i)//100)
    i, j = i[::stride], j[::stride]
    m = (xx[j]-xx[i])/(yy[j]-yy[i])
    ok = (side*m > 2.45) & (side*m < 4.9)
    if not ok.any():
        return None
    off = (xx[i]-m*yy[i])[ok]
    residuals = abs(xx - (m[ok,None]*yy + off[:,None]))
    best = np.argmin(np.minimum(residuals, 5.).sum(axis=1))
    support = residuals[best] <= 5.
    fits = []
    for xx, yy in zip(xs, ys):
        valid = support
        for limit in (5., 4., 4.):
            if (valid.sum() < 32 or np.ptp(yy[valid]) < 39.
                    or np.unique(rows[use][valid]).size < 32):
                return None
            vy, ux = yy[valid], xx[valid]
            dy = vy-vy.mean()
            slope = (dy @ (ux-ux.mean())) / (dy @ dy)
            intercept = ux.mean()-slope*vy.mean()
            residual = abs(xx-slope*yy-intercept)
            valid = residual <= limit
        if not 2.4 < side*slope < 4.9 or np.mean(residual[valid]**2) > 5.:
            return None
        fits.append((slope, intercept))
    return fits


def estimate(frame, cfg):
    """Return (horizon row, vanishing x, half difference of slopes) or None."""
    if frame.shape != (480,640,3) or frame.dtype != np.uint8 or not cfg.get('park_lens'):
        return None
    base = cfg['park_horizon_px']
    row0 = round(base)+17
    hsv = cv2.cvtColor(frame[row0:row0+68], cv2.COLOR_BGR2HSV)
    left = _line(cv2.inRange(hsv,(9,42,122),(39,255,255)), row0,-1,cfg)
    right = _line(cv2.inRange(hsv,(0,0,155),(179,85,255)), row0,1,cfg)
    if left is None or right is None:
        return None
    h, cx, _, yaw, *_ = cfg['park_lens']
    expected = cx - cfg['park_focal_px']*math.tan(yaw)
    estimates = []
    for n, ((ml,bl),(mr,br)) in enumerate(zip(left,right)):
        separation = mr-ml
        delta = (bl-br)/separation
        vx = cx + bl + ml*delta
        if (abs(separation-(.65+.03*n)/h) > .37 or abs(expected-vx)>25
                or abs(ml+mr) > 1.65):
            return None
        estimates.append((base+delta, vx, separation*.5))
    if abs(estimates[0][0]-estimates[1][0]) > .85:
        return None
    return tuple(float((a+b)*.5) for a,b in zip(*estimates))


class StartPitch:
    """Only accepts fresh, stationary pre-start frames. Never writes calibration."""
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.base = float(cfg['park_horizon_px'])
        self.locked = False
        self.samples = deque(maxlen=12)
        self.stamp = None
        self.value = None
        self.reason = 'waiting'

    def reset(self, reason):
        if not self.locked:
            self.samples.clear()
            self.value = None
            self.reason = reason

    def observe(self, frame, stamp, still):
        if self.locked:
            return
        if self.stamp is not None:
            dt = stamp-self.stamp
            if dt <= 0 or dt > .3:
                self.reset('stale')
                if dt <= 0:
                    return
        self.stamp = stamp
        if not still:
            self.reset('motion')
            return
        data = estimate(frame,self.cfg)
        if data is None:
            self.reset('lines')
            return
        horizon, vx, slope = data
        if not math.isfinite(horizon) or abs(horizon-self.base)>5.5 or not 150<=horizon<=255:
            self.reset('range')
            return
        self.samples.append((stamp,horizon,vx,slope))
        self.value = None
        self.reason = 'waiting'
        if len(self.samples)<7 or stamp-self.samples[0][0]<.30:
            return
        _, heights, axes, slopes = np.asarray(self.samples).T
        if np.ptp(heights)>.75 or np.ptp(axes)>4 or np.ptp(slopes)>.12:
            self.reason = 'unstable'
            return
        delta = float(np.median(heights)-self.base)
        self.value = round(self.base+(0. if abs(delta) < .50 else round(delta*2)*.5),2)
        self.reason = 'ready'

    def ready(self, now):
        return self.value is not None and (self.locked or 0 <= now-self.stamp <= .25)

    def status(self, now):
        valid = self.ready(now)
        row = self.value if valid else None
        cy = self.cfg['park_lens'][2]
        f = self.cfg['park_focal_px']
        correction = (math.degrees(math.atan((cy-row)/f)-math.atan((cy-self.base)/f))
                      if valid else None)
        return dict(ready=valid, locked=self.locked, row=row, count=len(self.samples),
                    delta_deg=round(correction,3) if valid else None,
                    reason='stale' if self.value is not None and not valid else self.reason)

