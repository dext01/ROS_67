"""Флажок, подтверждение подъёма и контроль коридора при ожидании в Hold."""
import cv2
import numpy as np

X_MIN = 0.06          # ближе — детали самого робота (как в BumpLine)


def stripe_on_right(frame):
    """Centre of a red/white striped flag on raw 640x480. Never a solid red shirt."""
    if frame is None or frame.shape != (480, 640, 3):
        return None, None
    h, s, v = cv2.split(cv2.cvtColor(frame[:230, 310:], cv2.COLOR_BGR2HSV))
    red = ((h < 11) | (h >= 166)) & (s >= 110) & (v >= 90)
    light = (v >= 130) & (s < 90)
    parts = cv2.connectedComponentsWithStats(red.astype('uint8'))[2][1:]
    bands = [(x+w/2+310, y+h/2, w) for x,y,w,h,n in parts
             if 18 <= w <= 105 and 5 <= h <= 45 and w >= 1.45*h and n >= 70]
    for x,y,w in sorted(bands, key=lambda q:q[1]):
        row = [(x,y)]
        for u,v,b in sorted(bands, key=lambda q:q[1]):
            a,z = row[-1]
            if (abs(u-a) > .38*w or not .5*w <= b <= 1.6*w
                    or not .20*w <= v-z <= .65*w):
                continue
            i,j = int((u+a)/2)-310, int((z+v)/2)
            if light[max(0,j-4):j+5,max(0,i-6):i+7].mean() < .24:
                continue
            row.append((u,v))
            if len(row) == 3:
                return np.mean(row, axis=0), red
    return None, red


def high_right_arm(frame, red, anchor):
    # On the 15:31 run the raised tip stayed in view. Require the actual
    # striped tip and the two long edges of the boom leading down to the
    # right, not merely an empty lidar scan or a disappearing patch of red.
    ax, ay = anchor
    x0 = max(0, int(ax)-360)
    if not (345 <= ax <= 515 and 75 <= ay <= 175):
        return False
    # The old tip location and the field straight ahead must be clear.
    if np.count_nonzero(red[int(ay)-40:int(ay)+54,x0:int(ax)-260]) >= 65:
        return False
    _, ids, parts, centres = cv2.connectedComponentsWithStats(red[:64].astype('uint8'))
    bands = []
    for j,(x,y,w,h,n) in enumerate(parts[1:],1):
        if not (120 <= n <= 700 and 23 <= w <= 72 and 9 <= h <= 34 and y+h <= 50):
            continue
        u,v = centres[j]
        if not (u+310 > ax+62 and v < ay-72):
            continue
        yy,xx = np.where(ids[y:y+h,x:x+w] == j)
        slope = float(np.dot(xx-xx.mean(),yy-yy.mean())/max(1.,np.sum((xx-xx.mean())**2)))
        if .28 < slope < .95:
            bands.append((float(u+310),float(v),int(y)))
    if len(bands) != 3:
        return False
    bands.sort(reverse=True)
    if bands[0][2] > 3:
        return False
    for (u,v,_),(x,y,_) in zip(bands,bands[1:]):
        if not (6 < u-x < 32 and 4 < y-v < 22):
            return False
        white = frame[int((v+y)/2)-3:int((v+y)/2)+4,int((u+x)/2)-4:int((u+x)/2)+5]
        if not white.size or np.mean(white.min(axis=2)>120)<.20:
            return False
    # At this resolution the outer end of the arm must be above row 50.
    # A shallow, partly raised arm and a vertical post both fail.
    tip = bands[-1][0]
    crop = cv2.cvtColor(frame[:193,440:],cv2.COLOR_BGR2GRAY)
    lines = cv2.HoughLinesP(cv2.Canny(crop,50,130),1,np.pi/180,32,
                            minLineLength=60,maxLineGap=10)
    if lines is None:
        return False
    edges = []
    for x,y,u,v in lines[:,0]:
        if u-x<35 or v-y<54 or v<105 or y>88:
            continue
        slope = float(v-y)/(u-x)
        if not 1.03 <= slope <= 2.1:
            continue
        at_top = x+440+(30-y)/slope
        if not tip-60 <= at_top <= tip+12:
            continue
        mid = x+440+(90-y)/slope
        if any(11 <= abs(mid-m) <= 37 and abs(slope-a)<.24 for m,a in edges):
            return True
        edges.append((mid,slope))
    return False


class RightGate:
    """Observe a lift to the right, in the original camera and axle frame."""
    def __init__(self):
        self.anchor = None
        self.rising = 0
        self.post = None
        self.post_count = 0
        self.clear = self.high = False

    def observe(self, frame, pts, settled):
        mark, red = stripe_on_right(frame)
        x,y = pts.T
        group = GateWatch.cluster(pts[(x > .20) & (x < .82) & (y < -.025) & (y >= -.28)])
        if self.anchor is None:
            if mark is None or mark[0]<345 or mark[1]<56 or group is None:
                return False, None
            self.anchor = mark
        if mark is not None and not settled:
            self.anchor = mark
        if mark is not None and settled:
            dx,dy = mark-self.anchor
            if dx >= 5 and dy <= -18 and dx < 145:
                self.rising = min(4,self.rising+1)
            elif dy >= -8:
                self.rising = 0
        self.clear = self.high = False
        if red is not None and self.rising >= 2 and mark is None and settled:
            # Legacy full lift. A visible tip requires separate geometry checks.
            roi = red[:int(self.anchor[1]+60), max(0,int(self.anchor[0])-360):]
            area = cv2.connectedComponentsWithStats(roi.astype('uint8'))[2][1:,4]
            self.clear = (np.count_nonzero(roi) < 280 and not np.any(area >= 65)
                          and float(frame[:220,320:,1].std()) > 12.)
            if not self.clear and float(frame[:220,320:,1].std()) > 12.:
                self.high = high_right_arm(frame, red, self.anchor)
                self.clear = self.high
        if not settled:
            post = GateWatch.cluster(pts[(x>.44) & (x<.78) & (y>.100) & (y<.24)])
            if post is not None and len(post)>=4 and np.ptp(post[:,0])<.04 and .018<np.ptp(post[:,1])<.085:
                centre = np.mean(post,axis=0)
                self.post_count = self.post_count+1 if self.post is not None and np.linalg.norm(centre-self.post)<.025 else 1
                self.post = centre
            else:
                self.post_count = 0
        return True, group

    def corridor(self, pts, ahead, half, heading):
        # The stop line can be at an angle. The existing pass controller
        # turns right towards west. Guard the union of the possible arcs.
        # Only an already measured fixed left post can lie outside that
        # envelope yet inside the old straight rectangle. No other exemptions.
        x,y = pts.T
        straight = ahead & (np.abs(y)<=half)
        if not .20 <= heading <= .44:
            return straight
        right = -.04 - np.maximum(0.,x-.05)*np.tan(heading)
        protected = straight | (ahead & (y<0) & (y>=right-half))
        if self.post_count < 5 or self.post is None or self.post[1] < .14:
            return protected
        fixed = (np.abs(x-self.post[0])<.025) & (np.abs(y-self.post[1])<.036)
        # Keep the entire first 35 cm and the full half-width. Allow for
        # >30 cm of turn lag, then at most 8 degrees of heading correction.
        left = half - np.maximum(0.,x-.32)*min(.14, heading-.12)
        return protected & ~(fixed & (x>.44) & (y>np.maximum(left,.120)))



class GateWatch:
    """Следит за флажком стрелы, пока робот стоит у стоп-линии."""

    def __init__(self, cfg):
        self.x_max = float(cfg.get("gate_flag_x_max_m", 0.90))
        self.flag_half = float(cfg.get("gate_flag_half_m", 0.20))
        self.body_half = float(cfg.get("gate_body_half_m", 0.15))
        self.need_seen = int(cfg.get("gate_flag_seen_scans", 5))
        self.need_open = int(cfg.get("gate_open_scans", 4))
        self.camera_only = bool(cfg.get("gate_camera_only_open", False))
        self.travel = 0.0
        self.shift_samples = self.age = 0
        self.lifted = self.visual = False
        self.seen = 0                 # сколько сканов видели флажок
        self.saw_closed = False       # флажок опущенной стрелы подтверждён
        self.place = None             # (x_min, v_min, x_max, v_max): где он стоял
        self.open_streak = 0
        self.flag_points = 0          # точек флажка в последнем скане
        self.flag_v = None            # его середина поперёк, м (плюс — слева)
        self.flag_x = None            # и дальность, м
        self.body_points = 0          # точек в коридоре корпуса
        self.place_busy = False
        self.alive = False
        self.right = RightGate()

    @staticmethod
    def cluster(points):
        """Ближайшая к оси робота группа из двух и более соседних точек."""
        if len(points) < 2:
            return None
        points = points[np.argsort(points[:, 1])]
        gap = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])) > 0.05
        groups = [g for g in np.split(points, np.flatnonzero(gap) + 1) if len(g) >= 2]
        if not groups:
            return None
        return min(groups, key=lambda g: float(np.min(np.abs(g[:, 1]))))

    def update(self, pts, settled=True, red_gone=False, *, raw=None, heading=0.):
        """Учесть новый скан (точки в системе робота). Вернуть True, когда можно ехать.

        settled означает, что робот успокоился после остановки.
        red_gone — независимое наблюдение камеры.
        """
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        ahead = (pts[:, 0] >= X_MIN) & (pts[:, 0] <= self.x_max)
        self.body_points = int(np.count_nonzero(ahead & (np.abs(pts[:, 1]) <= self.body_half)))
        # Пустой скан тоже «чистый», поэтому нужны настоящие отражения дальше по ходу.
        self.alive = int(np.count_nonzero((pts[:, 0] > 0.58) & (np.abs(pts[:, 1]) < 0.25))) >= 2

        was_right = self.right.anchor is not None
        on_right, flag = self.right.observe(raw, pts, settled)
        if on_right:
            if not was_right:
                self.seen = self.open_streak = 0
                self.place, self.saw_closed = None, False
            self.body_points = int(np.count_nonzero(self.right.corridor(pts,ahead,self.body_half,heading)))
        else:
            flag = self.cluster(pts[ahead & (np.abs(pts[:, 1]) <= self.flag_half)])
        self.flag_points = 0 if flag is None else len(flag)
        self.flag_v = None if flag is None else round(float(np.mean(flag[:, 1])), 3)
        self.flag_x = None if flag is None else round(float(np.min(flag[:, 0])), 3)
        if not self.saw_closed and flag is None:
            self.seen, self.place = 0, None
        if flag is not None and not (self.saw_closed and settled):
            if not self.saw_closed and self.place is not None:
                x0, v0, x1, v1 = self.place
                if abs(self.flag_x - (x0+x1)/2) > .09 or abs(self.flag_v - (v0+v1)/2) > .07:
                    self.seen, self.place = 0, None
            # Пока стрела не подтверждена и робот ещё докатывается, место уточняется.
            self.seen += 1
            box = np.concatenate((flag.min(axis=0), flag.max(axis=0)))
            if self.place is None:
                self.place = box
            else:
                self.place = np.concatenate((np.minimum(self.place[:2], box[:2]),
                                             np.maximum(self.place[2:], box[2:])))
            self.saw_closed = self.seen >= self.need_seen

        self.place_busy = False
        if self.place is not None:
            x0, v0, x1, v1 = self.place
            self.place_busy = bool(np.any((pts[:, 0] >= x0 - 0.05) & (pts[:, 0] <= x1 + 0.05)
                                          & (pts[:, 1] >= v0 - 0.03) & (pts[:, 1] <= v1 + 0.03)))

        # Проследить движение к правой стойке в плоскости стрелы.
        # При выпадении флажка дальняя стена остаётся видимой.
        if self.place_busy or not settled or not self.alive:
            self.shift_samples, self.travel, self.age, self.lifted = 0, 0., 0, False
        elif self.saw_closed and self.place is not None:
            self.age += 1
            x_mid, v_mid = (self.place[:2] + self.place[2:]) / 2
            trace = self.cluster(pts[(np.abs(pts[:, 0] - x_mid) < .065)
                                     & (pts[:, 1] < v_mid - .055)
                                     & (pts[:, 1] > v_mid - .38)])
            if trace is not None:
                shift = v_mid - float(np.mean(trace[:, 1]))
                if self.travel + .018 <= shift <= self.travel + .20:
                    self.shift_samples += 1
                    self.travel = shift
                    self.age = 0
                    self.lifted = self.shift_samples >= 2 and shift >= .155
            if self.age > 12:
                self.shift_samples, self.travel, self.lifted = 0, 0., False
        self.visual = self.right.clear if on_right else bool(red_gone)
        if on_right:
            # A shift of a lidar cluster alone cannot prove a full lift.
            self.lifted = False
            if self.right.high:
                # A partly visible tip also needs independent evidence of rightward
                # movement at the measured range of the closed flag.
                self.visual = self.visual and self.travel >= .055 and self.saw_closed
        path_clear = self.body_points == 0 and self.alive
        if self.saw_closed:
            open_now = path_clear and not self.place_busy and (self.visual or self.lifted)
        elif self.camera_only:
            open_now = path_clear and bool(red_gone)
        else:
            open_now = False
        self.open_streak = self.open_streak + 1 if (settled and open_now) else 0
        return self.is_open

    @property
    def is_open(self):
        return self.open_streak >= self.need_open

    def diag(self):
        return dict(gate_high_tip=bool(self.right.high), gate_right=bool(self.right.anchor is not None), gate_rise=int(self.right.rising),
                    gate_lidar_saw_closed=bool(self.saw_closed),
                    gate_lift_confirmed=bool(self.lifted or self.visual),
                    gate_trace_m=round(float(self.travel), 3),
                    gate_flag_scans=int(self.seen),
                    gate_flag_points=int(self.flag_points),
                    gate_flag_side_m=self.flag_v,
                    gate_flag_ahead_m=self.flag_x,
                    gate_body_points=int(self.body_points),
                    gate_flag_place_busy=bool(self.place_busy),
                    gate_lidar_alive=bool(self.alive),
                    gate_open_streak=int(self.open_streak))
