"""Fixed optical projection for the road detector, computed once per controller."""
import math
import cv2
import numpy as np


def projection(cfg):
    lens = cfg.get("park_lens")
    if not lens:
        return None
    h, cx, cy, yaw, roll, k1, k2 = lens
    f = cfg["park_focal_px"]
    pitch = math.atan((cy-cfg["park_horizon_px"])/f)
    # Rays of the reference road detector. Rotation around the same optical
    # centre plus the floor height scale. No generated or copied road markings.
    v, u = np.indices((480,640),dtype=np.float32)
    q, x = (v-240.)/215., (u-320.)/215.
    beta = math.atan(45./215.)
    along = math.cos(beta) - math.sin(beta)*q
    down = (math.sin(beta) + math.cos(beta)*q) * (h/.103)
    a = math.cos(yaw)*along + math.sin(yaw)*x
    b = math.cos(yaw)*x - math.sin(yaw)*along
    z = math.cos(pitch)*a + math.sin(pitch)*down
    xr = b/z
    yr = (math.cos(pitch)*down-math.sin(pitch)*a)/z
    rr = xr*xr+yr*yr
    mag = f/(1.+rr*(k1+k2*rr))
    uu = cx + mag*(math.cos(roll)*xr-math.sin(roll)*yr)
    vv = cy + mag*(math.sin(roll)*xr+math.cos(roll)*yr)
    seen = (rr<4.) & (z>0.) & (uu>=1.) & (uu<639.) & (vv>=1.) & (vv<479.)
    return cv2.convertMaps(np.where(seen,uu,-1.),np.where(seen,vv,-1.),cv2.CV_16SC2)


def view(image, maps, stage):
    if maps is None or stage in ('disarmed','wait_green','Парковка') or stage.startswith('PARK_'):
        return image
    return cv2.remap(image,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(70,70,70))

