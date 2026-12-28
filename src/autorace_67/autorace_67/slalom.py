"""Стройка: траектория между тремя блоками по измерениям лидара. Без ROS.

Почему отдельный модуль. Прежний регулятор задавал курс только по боковой ошибке и
целился в середину свободного промежутка (0,115–0,165 м от оси). Защитный коридор узла
(±0,136 м, 0,22 м вперёд и 0,238 м назад от ведущей оси, прогноз 0,6 с) проходит между
соседними блоками только по диагонали под 20–30°. Поворот запаздывал, и коридор задевал
блок. 26 декабря до стройки доехали 8 заездов: в двух робот вышел к парковке, в одном
прошёл блоки, но не подтвердил выход, в пяти остановился защитой. Блоки при этом стояли
по-разному: шаг от 0,43 до 0,67 м, просвет между внутренними краями от 0,16 до 0,31 м
(tools/replay_slalom.py по реальным сканам).

Что делает модуль:
  1. BoxTracker усредняет по сканам ближнюю грань и внутренний край каждого блока
     в системе полосы (u — вдоль, lat — поперёк, плюс влево).
  2. SlalomPath строит гладкую траекторию: рядом с блоком центр робота держится в
     clear_m от его внутреннего края, между блоками идёт косинусный переход.
  3. track() выдаёт курс с упреждением: наклон траектории плюс поправка по боковой
     ошибке, и угловую скорость с учётом кривизны.

Защитные проверки узла и миссии не меняются. Модуль только выбирает команду.
"""
import math

import numpy as np

BOX_DEPTH = 0.085           # размер блока вдоль полосы, м
BOX_WIDTH = 0.180           # поперёк полосы, м
NOMINAL_EDGE = 0.098        # внутренний край блока от оси полосы по модели трассы, м


def lane_points(pts, u, lat, heading):
    """Точки лидара из системы ведущей оси в систему полосы."""
    if len(pts) == 0:
        return np.empty((0, 2))
    c, s = math.cos(heading), math.sin(heading)
    x, y = pts[:, 0], pts[:, 1]
    return np.column_stack((u + x * c - y * s, lat + x * s + y * c))


def find_boxes(lane_pts, u, lat_centre, half_window=0.42, ahead=1.75, behind=0.30):
    """Найти блоки как компактные группы точек. Вернуть [(u_ближняя, lat_min, lat_max, n)]."""
    if len(lane_pts) == 0:
        return []
    m = ((lane_pts[:, 0] >= u - behind) & (lane_pts[:, 0] <= u + ahead)
         & (np.abs(lane_pts[:, 1] - lat_centre) <= half_window))
    sub = lane_pts[m]
    if len(sub) < 3:
        return []
    sub = sub[np.argsort(sub[:, 0])]
    groups, start = [], 0
    for i in range(1, len(sub) + 1):
        if i == len(sub) or sub[i, 0] - sub[i - 1, 0] > 0.14:
            groups.append(sub[start:i])
            start = i
    found = []
    for g in groups:
        if len(g) < 3:
            continue
        depth = float(g[:, 0].max() - g[:, 0].min())
        width = float(g[:, 1].max() - g[:, 1].min())
        if depth > BOX_DEPTH + 0.10 or width > BOX_WIDTH + 0.08:
            continue
        found.append((float(np.percentile(g[:, 0], 10)), float(g[:, 1].min()), float(g[:, 1].max()), len(g)))
    return found


def close_pair(boxes, side, heading):
    """A late pair is usable only on an oblique approach toward the first box."""
    if side is None or side * heading >= -.15:
        return False
    a, b = boxes[:2]
    edge = a[2] if side > 0 else -a[1]
    opposite = b[1] if side > 0 else -b[2]
    return (.26 <= a[0] < .45 and .38 <= b[0]-a[0] <= .75
            and a[3] >= 10 and b[3] >= 5
            and .085 <= a[2]-a[1] <= .24 and .07 <= b[2]-b[1] <= .24
            and -.25 <= edge <= .035 and .09 <= opposite-edge <= .32)


def pair_side(boxes):
    """Сторона первого блока по паре блок 1 — блок 2: они всегда чередуются.

    Возвращает +1, если первый блок справа и объезжать его слева, −1 наоборот,
    None, если пары нет. Не зависит от того, где робот считает ось полосы.
    """
    if len(boxes) < 2:
        return None
    first, second = boxes[0], boxes[1]
    du = second[0] - first[0]
    dy = (second[1] + second[2]) / 2 - (first[1] + first[2]) / 2
    if not (0.22 <= du <= 0.80 and 0.22 <= abs(dy) <= 0.55):
        return None
    return 1 if dy > 0 else -1


class BoxTracker:
    """Положение блоков в системе полосы, усреднённое по последним сканам."""

    def __init__(self, first_side, spacing=0.49, keep=7):
        self.sign = [first_side, -first_side, first_side]   # +1: объезд слева от блока
        self.spacing = spacing
        self.keep = keep
        self.face = [[], [], []]
        self.edge = [[], [], []]
        self.axle_u = math.inf
        self.last_stamp = None
        self.pairs = [[], []]
        self.last_scan = None
        self.third_candidate = None

    def known(self, k):
        return len(self.face[k]) >= 2

    def face_u(self, k):
        """Ближняя грань блока k: измеренная или предсказанная по шагу."""
        if self.face[k]:
            return float(np.median(self.face[k]))
        if k == 0:
            return None
        previous = self.face_u(k - 1)
        return None if previous is None else previous + self.step()

    def step(self):
        """Шаг между блоками: измеренный, если видны два соседних, иначе номинальный."""
        steps = [float(np.median(self.face[k + 1]) - np.median(self.face[k]))
                 for k in range(2) if self.face[k] and self.face[k + 1]]
        if steps:
            return max(0.30, min(0.75, float(np.mean(steps))))
        return self.spacing

    def edge_lat(self, k):
        """Внутренний край блока k (обращённый к свободной стороне)."""
        if self.edge[k]:
            return float(np.median(self.edge[k]))
        centre = self.centre()
        return None if centre is None else centre - self.sign[k] * NOMINAL_EDGE

    def centre(self):
        """Ось полосы: середина между внутренними краями соседних блоков."""
        mids = [(np.median(self.edge[k]) + np.median(self.edge[k + 1])) / 2
                for k in range(2) if self.edge[k] and self.edge[k + 1]]
        if mids:
            return float(np.mean(mids))
        for k in range(3):
            if self.edge[k]:
                return float(np.median(self.edge[k]) + self.sign[k] * NOMINAL_EDGE)
        return None

    def measured_step(self, k):
        samples = self.pairs[k]
        if len(samples) >= 5:
            return float(np.median(samples))
        return self.face_u(k+1) - self.face_u(k)

    def passage(self, k):
        """Estimated inner corners in road coordinates. Never grants clearance."""
        if k not in (0, 1) or min(len(self.face[k]), len(self.face[k+1]),
                                  len(self.edge[k]), len(self.edge[k+1])) < 3:
            return None
        back, front = self.face_u(k) + BOX_DEPTH, self.face_u(k+1)
        y0, y1 = self.edge_lat(k), self.edge_lat(k+1)
        return (back, front, self.sign[k] * (y1-y0), (y0+y1)*.5)

    def too_tight(self, k):
        """Шаг измеряется между ближними гранями, просвет поперёк — со знаком."""
        if min(len(self.face[k]), len(self.face[k+1])) < 5:
            return False
        step = self.measured_step(k)
        samples = self.pairs[k]
        # Оценка по синхронным парам меньше зависит от положения и угла входа.
        # Вблизи боковая стенка искажает ближнюю грань. Текущее сужение
        # всё равно контролируется по скану, включая задние углы корпуса.
        if step >= .385 and self.face_u(k+1) - self.face_u(k) >= .385:
            return False
        # Для близких блоков нужен подтверждённый разнос внутренних краёв.
        # Это предварительная проверка. Контур на каждом скане проверяется отдельно.
        if min(len(self.edge[k]), len(self.edge[k+1])) < 5:
            return True
        opening = self.sign[k] * (self.edge_lat(k+1) - self.edge_lat(k))
        if step < .35 or opening < .17:
            return True
        if len(samples) < 9 and self.face_u(k) - self.axle_u > .32:
            return False
        return step < .373

    def seed(self, k, u_face, edge):
        self.face[k].append(u_face)
        self.edge[k].append(edge)

    def update(self, scan_id, lane_pts, u):
        """Сопоставить группы точек с блоками. Один раз на скан."""
        if scan_id is self.last_scan:
            return
        stamp = getattr(getattr(scan_id, "header", None), "stamp", None)
        if stamp is not None and (stamp.sec or stamp.nanosec):
            key = (stamp.sec, stamp.nanosec)
            if self.last_stamp is not None and key <= self.last_stamp:
                return
            self.last_stamp = key
        self.last_scan = scan_id
        self.axle_u = u
        visible = {}
        centre = self.centre()
        if centre is None:
            return
        previous = self.third_candidate
        self.third_candidate = None
        for u_near, lat_min, lat_max, count in find_boxes(lane_pts, u, centre):
            best, best_d = None, 0.20
            for k in range(3):
                expected = self.face_u(k)
                if expected is None:
                    continue
                d = abs(u_near - expected)
                if d < best_d:
                    best, best_d = k, d
            if best is None:
                # The last spacing can differ by >20 cm from the first.
                # Reacquire only a third block on its expected side,
                # in front, with a matching return on two consecutive scans.
                if (self.known(0) and self.known(1) and not self.face[2]
                        and count >= 5 and u_near-u > .12
                        and .373 <= u_near-self.face_u(1) <= .72
                        and .09 <= (centre-(lat_min+lat_max)/2)*self.sign[2] <= .32):
                    edge = lat_max if self.sign[2] > 0 else lat_min
                    if not .035 <= (centre-edge)*self.sign[2] <= .22:
                        continue
                    self.third_candidate = (u_near, edge)
                    if (previous is not None and abs(previous[0]-u_near) < .035
                            and abs(previous[1]-edge) < .04):
                        self.seed(2, *previous)
                        self.seed(2, u_near, edge)
                        self.third_candidate = None
                continue
            edge = lat_max if self.sign[best] > 0 else lat_min
            # Блок должен стоять со своей стороны от оси.
            if (edge - centre) * self.sign[best] > 0.06:
                continue
            # Ближняя грань видна, пока блок впереди оси. Сбоку видна только боковая стенка.
            if u_near - u > 0.02:
                if u_near - u > .12:
                    visible[best] = u_near
                self.face[best] = (self.face[best] + [u_near])[-self.keep:]
            self.edge[best] = (self.edge[best] + [edge])[-self.keep:]

        for i in (0, 1):
            if i in visible and i+1 in visible:
                self.pairs[i] = (self.pairs[i] + [visible[i+1]-visible[i]])[-21:]


class SlalomPath:
    """Гладкая траектория центра ведущей оси между блоками в системе полосы."""

    def __init__(self, tracker, u0, lat0, clear_m=0.171, exit_m=0.45, lead_m=0.0, hold_m=0.0):
        self.tracker = tracker
        self.entry = (u0, lat0)
        self.aligning = False
        self.clear = clear_m
        self.exit_m = exit_m
        self.lead = lead_m
        # Сколько ещё ехать ровно после середины блока. Корпус за осью длиной 231 мм:
        # если повернуть сразу, задний угол проходит в 2–3 см от дальнего угла блока.
        self.hold = hold_m

    # Запас и ровный участок требуют места. При шаге блоков 0,46 м и больше берутся полные
    # clear_m и hold_m, при 0,42 м и меньше — прежние 17,1 см без ровного участка, между
    # ними линейно. Иначе на тесной расстановке переход к следующему блоку получается
    # таким крутым, что срабатывает защитная проверка узла.
    TIGHT_CLEAR, STEP_TIGHT, STEP_FULL = 0.171, 0.42, 0.46

    def align_entry(self, u, lat, heading):
        """Spend motion on yaw before the first inner corner enters the guard."""
        t = self.tracker
        side = t.sign[0]
        face = t.face_u(0)
        if face is None or not .19 <= face-u <= .51 or u-self.entry[0] > .16:
            self.aligning = False
            return False
        gap = side*(lat-t.edge_lat(0))
        target = min(.45, math.atan2(.175-gap, face-u))
        if not self.aligning:
            self.aligning = (side*heading < -.14 and .025 <= gap <= .23
                             and gap + (face-u)*math.tan(side*heading) < .115)
        if side*heading >= target or abs(heading) > .60:
            self.aligning = False
        return self.aligning

    def room(self, k, both=True):
        """0..1: насколько шаг рядом с блоком k позволяет полный запас."""
        t = self.tracker
        gaps = []
        for a in ((k - 1, k) if both else (k,)):
            first, second = t.face_u(a) if 0 <= a <= 2 else None, t.face_u(a + 1) if 0 <= a + 1 <= 2 else None
            if first is not None and second is not None:
                gaps.append(second - first)
        if not gaps:
            return 1.0
        return max(0.0, min(1.0, (min(gaps) - self.STEP_TIGHT) / (self.STEP_FULL - self.STEP_TIGHT)))

    def clear_at(self, k):
        tight = min(self.TIGHT_CLEAR, self.clear)
        # На коротком переходе уменьшаем боковой размах максимум на 6 мм у его концов.
        # Не менять соседний широкий переход на основании прогноза третьего блока.
        t = self.tracker
        steps = [t.measured_step(i) for i in (0, 1)
                 if k in (i, i+1) and t.known(i) and t.known(i+1)]
        blend = max(0., min(1., (.385 - min(steps, default=1.)) / .005))
        return tight + (self.clear - tight) * self.room(k) - min(.006, max(0., tight-.15))*blend

    def pinch(self, k):
        gap = self.tracker.passage(k)
        if gap is None:
            return 0.
        back, front, opening, _ = gap
        # The short-step path already has a separate corner correction.
        room = max(0., min(1., (front - back + BOX_DEPTH - .43) / .025))
        return room * max(0., min(1., (.18 - opening) / .02))

    def hold_at(self, k):
        # With equal clearances, dropping the flat segment puts the cosine
        # midpoint exactly halfway between the two measured inner corners.
        return self.hold * self.room(k, both=False) * (1. - self.pinch(k))

    def passage_preview(self, u):
        """Lead the turn by up to 15 mm when the inner corners pinch the S.
        Fade back before the next box. Keep the existing short-step strategy.
        """
        for k in (0, 1):
            gap = self.tracker.passage(k)
            if gap is None:
                continue
            back, front, opening, _ = gap
            face = back - BOX_DEPTH
            if not (face - .19 < u < front - .07 and opening < .18):
                continue
            weight = min(1., (u - face + .19) / .09, (front - u - .07) / .12)
            return .015 * self.pinch(k) * weight
        return 0.

    def waypoints(self):
        t = self.tracker
        pts = [self.entry]
        last = None
        for k in range(3):
            face, edge = t.face_u(k), t.edge_lat(k)
            if face is None or edge is None:
                break
            lat = edge + t.sign[k] * self.clear_at(k)
            centre_u = face + BOX_DEPTH / 2
            # При lead > 0 смещение к первому блоку набирается заранее. По умолчанию 0:
            # робот подходит к блоку по диагонали «от него» и выравнивается уже рядом.
            if k == 0 and self.lead > 0 and face - self.lead > pts[-1][0] + 0.12:
                pts.append((face - self.lead, lat))
            if centre_u > pts[-1][0] + 0.05:
                pts.append((centre_u, lat))
            hold = self.hold_at(k)
            if hold > 0.005 and pts[-1][1] == lat:
                pts.append((centre_u + hold, lat))
            last = pts[-1] if pts[-1][1] == lat else (centre_u, lat)
        centre = t.centre()
        if last is not None and centre is not None and len(pts) >= 2 and t.face_u(2) is not None:
            pts.append((last[0] + self.exit_m, centre))
        return pts

    def reference(self, u):
        """Вернуть (lat, наклон dlat/du, кривизну d2lat/du2) в точке u."""
        pts = self.waypoints()
        if u <= pts[0][0]:
            return pts[0][1], 0.0, 0.0
        for (ua, la), (ub, lb) in zip(pts[:-1], pts[1:]):
            if u <= ub:
                span = ub - ua
                s = (u - ua) / span
                d = lb - la
                return (la + d * (1 - math.cos(math.pi * s)) / 2,
                        d * math.pi * math.sin(math.pi * s) / (2 * span),
                        d * math.pi ** 2 * math.cos(math.pi * s) / (2 * span ** 2))
        return pts[-1][1], 0.0, 0.0

    def track(self, u, lat, heading, speed, k_lat=3.2, k_yaw=2.2, max_turn=0.30, lag_s=0.55,
              max_angle=0.62):
        """Курс и угловая скорость. heading — курс относительно оси полосы, рад."""
        # На коротком шаге сближение с коробкой опасно задним углом.
        # Смещаем точку смены кривизны до 42 мм вперёд (сравнимо
        # с половиной глубины блока), не меняя защитный коридор.
        t = self.tracker
        if t.known(0) and t.known(1):
            gaps = [t.face_u(1) - t.face_u(0)]
            if t.known(2):
                gaps.append(t.face_u(2) - t.face_u(1))
            tight = max(0., min(1., (.44 - min(gaps)) / .03))
            # При входе со свободной стороны нельзя задерживать первый
            # манёвр. Возвращаем полную поправку после прохождения блока.
            approach = (self.entry[1] - t.centre()) * t.sign[0]
            blend = max(0., min(1., (u - t.face_u(0) - .10) / .20))
            entry = 0. if approach > .08 else .036
            # При заходе по центру больший сдвиг зажимает передний угол у второго блока.
            shift = .032 if abs(approach) <= .08 else entry + (.042 - entry) * blend
            u -= tight * shift * max(.60, min(1., (min(gaps) - .39) / .03))
        u += self.passage_preview(u)
        ahead = u + max(0.03, speed * lag_s)
        lat_ref, _, _ = self.reference(u)
        _, slope, curvature = self.reference(ahead)
        angle = math.atan(slope) + math.atan(k_lat * (lat_ref - lat))
        angle = max(-max_angle, min(max_angle, angle))
        feed = speed * curvature / (1 + slope * slope) ** 1.5
        turn = k_yaw * math.atan2(math.sin(angle - heading), math.cos(angle - heading)) + feed
        return max(-max_turn, min(max_turn, turn)), angle, lat_ref
