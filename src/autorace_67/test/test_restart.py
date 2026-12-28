"""Регрессионные тесты сборки Restart: по одному на каждый разобранный отказ.

Входные данные синтетические. Тесты проверяют логику, а не заезд на трассе.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import math

import cv2
import numpy as np
import pytest
import yaml

from autorace_67 import bibika
from autorace_67.bibika import LaunchAssist, safe_slalom_turn
from autorace_67.control import slalom_scan_fault
from autorace_67.motionwatch import MotionWatch
from autorace_67.reasons import CHECK_RU, REASON_RU, describe
from autorace_67.recorder import FrameRecorder
from autorace_67.slalom import (BOX_DEPTH, BOX_WIDTH, BoxTracker, SlalomPath, find_boxes,
                                lane_points, pair_side)
from autorace_67.start import StartSection, track_light
from test_bibika import fixture, start_from


# ---------------------------------------------------------------- 17:44: остановка после пяти полос
def after_stripes(monkeypatch, vision=None):
    """Миссия сразу после паузы на полосах. vision=None: оценки кривой нет."""
    monkeypatch.setattr(bibika, 'SimpleNamespace', lambda **kw: NS(**{**kw, 'start_stage': 'bumps'}))
    result = ((vision, [], [], []), vision is not None)
    monkeypatch.setattr(bibika, 'curve_consensus', lambda *_: result)
    mission, scan, step = fixture()
    for i in range(7):
        step(i)
    assert mission.stage == 'BUMPS_ZIGZAG'
    return mission, scan, step


def test_standing_blind_after_stripes_keeps_trying(monkeypatch):
    """17:44. Привод ещё не тронулся, оценки полосы нет: раньше через 2,2 с mission_stop."""
    mission, _, step = after_stripes(monkeypatch)
    commands = [step(i) for i in range(7, 47)]           # 4,0 с без движения
    assert mission.stage == 'BUMPS_ZIGZAG' and mission.stop_info is None
    assert all(v >= .10 for v, _ in commands)
    assert any(v == .18 for v, _ in commands)            # просьба тронуться через окно 0,18
    assert all(abs(w) <= .18 for v, w in commands if v == .18)


def test_moving_blind_stops_with_named_cause(monkeypatch):
    """Если полосы нет и в движении, остановка остаётся, но с первичной причиной."""
    mission, _, step = after_stripes(monkeypatch)
    mission.od.twist.twist.linear.x = .10
    for i in range(7, 80):
        step(i, (i - 7) * .010)
        if mission.stage != 'BUMPS_ZIGZAG':
            break
    assert mission.stage == 'mission_stop'
    info = mission.stop_info
    assert info['code'] == 'vision_timeout' and info['stage'] == 'BUMPS_ZIGZAG'
    assert .30 <= info['path_m'] <= .44 and info['moving_s'] <= 4.6
    assert 'разметка' in describe('mission_stop', info)


def test_blind_standstill_has_a_backstop(monkeypatch):
    mission, _, step = after_stripes(monkeypatch)
    for i in range(7, 140):
        step(i)
        if mission.stage != 'BUMPS_ZIGZAG':
            break
    # При неподвижности двух попыток достаточно. Общий таймер потери
    # разметки остаётся отдельной защитой и проверяется ниже.
    assert mission.stage == 'mission_stop' and mission.stop_info['code'] == 'launch_stalled'
    assert mission.stop_info['attempts'] == 2 and 6 <= mission.stop_info['waited_s'] <= 6.2


def test_front_corridor_stop_is_named(monkeypatch):
    """Вторая ветвь того же mission_stop: теперь её видно отдельно."""
    mission, scan, step = after_stripes(monkeypatch, .05)
    scan.ranges[0:4] = [.36] * 4
    assert step(7) == (0., 0.) and mission.stage == 'mission_stop'
    assert mission.stop_info['code'] == 'front_corridor'
    assert mission.stop_info['distance_m'] == pytest.approx(.23, abs=.005)
    assert mission.stop_info['limit_m'] == .24


def test_failed_check_keeps_its_text(monkeypatch):
    mission, _, step = after_stripes(monkeypatch, .05)
    monkeypatch.setattr(bibika, 'curve_consensus', lambda *_: ((.05, [], [], []), False))
    mission.od.twist.twist.linear.x = .10
    with pytest.raises(RuntimeError, match='unconfirmed lane after stripes'):
        for i in range(7, 90):
            step(i, (i - 7) * .010)
    assert mission.stop_info['code'] == 'mission_error'
    assert mission.stop_info['check'] == 'unconfirmed lane after stripes'
    assert 'полоса не подтверждена' in describe('mission_error', mission.stop_info)


def test_every_check_has_russian_text():
    source = open(bibika.__file__, encoding='utf-8').read()
    import re
    checks = set(re.findall(r'require\([^\n]*?,\s*"([^"]+)"\)', source))
    checks |= set(re.findall(r"require\([^\n]*?,\s*'([^']+)'\)", source))
    checks |= set(re.findall(r'RuntimeError\(["\']([^"\']+)["\']\)', source))
    startup = {'invalid bump interval', 'invalid bump speed', 'invalid parking depth',
               'invalid parking dwell', 'invalid return speed profile', 'invalid finish distance',
               'invalid blind limits', 'invalid launch speed', 'invalid slalom clearance',
               'parking geometry'}
    missing = checks - startup - set(CHECK_RU)
    assert not missing, missing
    assert all(REASON_RU[k] for k in ('mission_stop', 'mission_error', 'obstacle', 'lane_lost'))


# ---------------------------------------------------------------- трогание после пауз
def test_launch_assist_sequence():
    a = LaunchAssist({})
    assert a.request(0.00, .10, 0., 0., .18) == .10
    assert a.request(0.20, .10, 0., 0., .18) == .10          # ещё не 0,25 с
    assert a.request(0.26, .10, 0., 0., .18) == .18
    assert a.request(0.60, .10, .03, 0., .18) == .18         # едва сдвинулся: держим
    assert a.request(0.70, .10, .06, 0., .18) == .10         # поехал: снимаем
    assert a.count == 1


def test_launch_assist_gives_up_and_waits():
    a = LaunchAssist({})
    a.request(0., .10, 0., 0., .18)
    assert a.request(.3, .10, 0., 0., .18) == .18
    assert a.request(2.0, .10, 0., 0., .18) == .10           # 1,6 с прошло, колёса стоят
    assert a.request(2.3, .10, 0., 0., .18) == .10           # пауза перед новой попыткой
    assert a.request(2.4, .10, 0., 0., .18) == .10
    assert a.request(3.0, .10, 0., 0., .18) == .18


@pytest.mark.parametrize('wanted,boost', [(.10, None), (.0, .18), (.18, .18), (-.10, .18)])
def test_launch_assist_never_invents_speed(wanted, boost):
    a = LaunchAssist({})
    for t in np.arange(0, 3, .1):
        assert a.request(float(t), wanted, 0., 0., boost) == wanted


def test_launch_assist_can_be_switched_off():
    a = LaunchAssist({'launch_assist': False})
    assert all(a.request(float(t), .10, 0., 0., .18) == .10 for t in np.arange(0, 3, .1))


def test_no_launch_with_object_in_protective_sector(monkeypatch):
    """При v > 0,09 узел останавливает по сырому порогу 0,35 м. Туда не разгоняемся."""
    mission, scan, step = after_stripes(monkeypatch, .05)
    scan.ranges[10] = .30                                # 10° от оси, вне коридора бампера
    commands = [step(i) for i in range(7, 30)]
    assert mission.stage == 'BUMPS_ZIGZAG'
    assert max(v for v, _ in commands) == .10


# ---------------------------------------------------------------- стройка
CFG = yaml.safe_load((Path(__file__).parents[1] / 'config' / 'bibika10.yaml').read_text())
CLEAR, HOLD = CFG['slalom_clear_m'], CFG['slalom_hold_m']
FRONT, REAR, HALF_W = .048, .231, .11025      # корпус относительно ведущей оси, м


def box_points(centre_u, centre_lat, step=.01):
    """Точки по периметру блока в системе полосы."""
    us = np.arange(centre_u - BOX_DEPTH / 2, centre_u + BOX_DEPTH / 2 + 1e-9, step)
    lats = np.arange(centre_lat - BOX_WIDTH / 2, centre_lat + BOX_WIDTH / 2 + 1e-9, step)
    pts = [(u, lat) for u in us for lat in (lats[0], lats[-1])]
    pts += [(u, lat) for lat in lats for u in (us[0], us[-1])]
    return np.array(pts)


def box_polygon(centre_u, centre_lat):
    du, dl = BOX_DEPTH / 2, BOX_WIDTH / 2
    return np.array([(centre_u - du, centre_lat - dl), (centre_u + du, centre_lat - dl),
                     (centre_u + du, centre_lat + dl), (centre_u - du, centre_lat + dl)])


def body_polygon(u, lat, heading):
    c, s = math.cos(heading), math.sin(heading)
    return np.array([(u + c * dx - s * dy, lat + s * dx + c * dy)
                     for dx, dy in ((FRONT, HALF_W), (FRONT, -HALF_W), (-REAR, -HALF_W), (-REAR, HALF_W))])


def polygon_gap(a, b):
    """Расстояние между выпуклыми многоугольниками, 0 при пересечении."""
    apart = False
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        for axis in np.column_stack((-edges[:, 1], edges[:, 0])):
            pa, pb = a @ axis, b @ axis
            apart |= pa.max() < pb.min() or pb.max() < pa.min()
    if not apart:
        return 0.
    best = np.inf
    for p, q in ((a, b), (b, a)):
        q2 = np.roll(q, -1, axis=0)
        for point in p:
            ab, ap = q2 - q, point - q
            t = np.clip((ap * ab).sum(1) / (ab * ab).sum(1), 0, 1)
            best = min(best, float(np.hypot(*(ap - t[:, None] * ab).T).min()))
    return best


def layout(first_side, faces=(.80, 1.29, 1.78), offset=.188, centre=0.):
    """first_side=+1: первый блок справа, объезд слева."""
    return [(face + BOX_DEPTH / 2, centre - side * offset)
            for face, side in zip(faces, (first_side, -first_side, first_side))]


def to_axle(world_pts, u, lat, heading):
    c, s = math.cos(heading), math.sin(heading)
    du, dl = world_pts[:, 0] - u, world_pts[:, 1] - lat
    return np.column_stack((c * du + s * dl, -s * du + c * dl))


def as_scan(axle_pts, n=720):
    """Скан лидара из точек в системе оси: лидар в -0,13 м, рамка развёрнута на π."""
    ranges = np.full(n, 3., dtype=float)
    inc = 2 * math.pi / n
    x, y = axle_pts[:, 0] + .13, axle_pts[:, 1]
    angle = np.arctan2(y, x) - math.pi
    index = np.round((np.arctan2(np.sin(angle), np.cos(angle)) + math.pi) / inc).astype(int) % n
    np.minimum.at(ranges, index, np.hypot(x, y))
    return NS(ranges=ranges.tolist(), angle_min=-math.pi, angle_increment=inc, range_min=.05, range_max=16.)


@pytest.mark.parametrize('first', [1, -1])
def test_pair_gives_first_box_side_from_any_offset(first):
    boxes = layout(first)
    for robot_lat in (-.28, 0., .25):                    # робот ещё в повороте, не на оси
        world = np.vstack([box_points(*b) for b in boxes[:2]])
        seen = find_boxes(lane_points(to_axle(world, 0., robot_lat, 0.), 0., 0., 0.), 0., 0.,
                          half_window=.62, ahead=1.55, behind=-.25)
        assert len(seen) == 2 and pair_side(seen) == first


def test_pair_needs_two_alternating_blocks():
    one = find_boxes(box_points(.8, .19), 0., 0., half_window=.62)
    assert pair_side(one) is None
    same_side = find_boxes(np.vstack([box_points(.8, .19), box_points(1.3, .19)]), 0., 0., half_window=.62)
    assert len(same_side) == 2 and pair_side(same_side) is None


def test_tracker_measures_real_spacing():
    """26.12 в 13:41 шаг был 0,47 и 0,67 м, а не 0,49."""
    boxes = layout(1, faces=(.41, .88, 1.55))
    t = BoxTracker(1, spacing=.49)
    t.seed(0, .41, boxes[0][1] + BOX_WIDTH / 2)
    assert t.face_u(1) == pytest.approx(.90) and t.face_u(2) == pytest.approx(1.39)
    world = np.vstack([box_points(*b) for b in boxes])
    for k in range(4):
        t.update(object(), world, 0.)
    assert t.face_u(1) == pytest.approx(.88, abs=.015) and t.face_u(2) == pytest.approx(1.55, abs=.015)
    assert t.centre() == pytest.approx(0., abs=.01)
    assert [t.known(k) for k in range(3)] == [True, True, True]


@pytest.mark.parametrize('first', [1, -1])
def test_path_runs_straight_beside_each_block_then_turns(first):
    boxes = layout(first)
    t = BoxTracker(first)
    for k, (centre_u, centre_lat) in enumerate(boxes):
        t.seed(k, centre_u - BOX_DEPTH / 2, centre_lat + t.sign[k] * BOX_WIDTH / 2)
    path = SlalomPath(t, 0., 0., clear_m=CLEAR, hold_m=HOLD)
    for k, (centre_u, centre_lat) in enumerate(boxes):
        edge = centre_lat + t.sign[k] * BOX_WIDTH / 2
        for u in (centre_u, centre_u + HOLD):             # ровный участок после середины блока
            lat, slope, _ = path.reference(u)
            assert (lat - edge) * t.sign[k] == pytest.approx(CLEAR, abs=1e-6)
            assert abs(slope) < 1e-6
    us = np.arange(0., boxes[-1][0] + .5, .005)
    slopes = np.array([path.reference(u)[1] for u in us])
    assert np.abs(np.diff(slopes)).max() < .09 and np.abs(np.arctan(slopes)).max() < math.radians(36)
    assert path.reference(boxes[-1][0] + HOLD + .45)[0] == pytest.approx(t.centre(), abs=1e-6)


def drive_slalom(first, faces, start_lat=0., start_heading=0., lag=.55, clear=CLEAR, hold=HOLD):
    """Упрощённая модель: постоянная скорость, запаздывание курса, настоящие трекер, траектория,
    охранник команды и проверка узла на каждом шаге. Возвращает срабатывания защиты и зазор."""
    boxes = layout(first, faces)
    world = np.vstack([box_points(*b) for b in boxes])
    polygons = [box_polygon(*b) for b in boxes]
    t = BoxTracker(first)
    seen = find_boxes(lane_points(to_axle(world, 0., start_lat, start_heading), 0., start_lat, start_heading),
                      0., 0., half_window=.62)
    t.seed(0, seen[0][0], seen[0][2] if first > 0 else seen[0][1])
    t.seed(1, seen[1][0], seen[1][1] if first > 0 else seen[1][2])
    path = SlalomPath(t, 0., start_lat, clear_m=clear, hold_m=hold)
    u, lat, heading, rate = 0., start_lat, start_heading, 0.
    dt, v = .075, CFG['slalom_speed']
    trips, gap = 0, 1.
    while u < boxes[-1][0] + .5:
        axle = to_axle(world, u, lat, heading)
        scan = as_scan(axle)
        t.update(object(), lane_points(axle, u, lat, heading), u)
        wanted, _, _ = path.track(u, lat, heading, v)
        turn = safe_slalom_turn(scan, -.13, v, wanted)
        trips += slalom_scan_fault(scan, math.pi, -.13, v, turn) is not None
        body = body_polygon(u, lat, heading)
        gap = min([gap] + [polygon_gap(body, polygon) for polygon in polygons])
        rate += (turn - rate) * dt / lag
        heading += rate * dt
        u += v * math.cos(heading) * dt
        lat += v * math.sin(heading) * dt
    return trips, gap, t


STEPS = {'0,49 (номинал)': (.80, 1.29, 1.78), '0,47 и 0,67 (26.12)': (.80, 1.27, 1.94),
         '0,46': (.80, 1.26, 1.72), '0,43': (.80, 1.23, 1.66)}


CASES = [(name, gap, start, lag)
         for name, gap in (('0,49 (номинал)', .030), ('0,47 и 0,67 (26.12)', .030))
         for start, lag in (((0., 0.), .3), ((0., 0.), .8), ((.20, -.35), .55), ((-.20, .35), .55))]
# Тесные расстановки: запас и ровный участок уменьшаются сами (SlalomPath.room).
CASES += [(name, gap, (0., 0.), lag) for name, gap in (('0,46', .025), ('0,43', .003)) for lag in (.3, .8)]


@pytest.mark.parametrize('first', [1, -1])
@pytest.mark.parametrize('name,least_gap,start,lag', CASES)
def test_slalom_keeps_clear_in_both_mirrored_layouts(first, name, least_gap, start, lag):
    """Оба зеркальных порядка, четыре шага блоков, вход с оси и по диагонали, курс отстаёт на
    0,3–0,8 с. При шаге 0,43 м робот проходит без касания, но запас меньше сантиметра."""
    trips, gap, tracker = drive_slalom(first, STEPS[name], *start, lag=lag)
    assert trips == 0                                    # защита узла ни разу не сработала бы
    assert gap >= least_gap                              # корпус не ближе этого к любому блоку
    assert all(tracker.known(k) for k in range(3))


def test_clearance_shrinks_only_when_blocks_are_close():
    def path_for(faces):
        t = BoxTracker(1)
        for k, (centre_u, centre_lat) in enumerate(layout(1, faces)):
            t.seed(k, centre_u - BOX_DEPTH / 2, centre_lat + t.sign[k] * BOX_WIDTH / 2)
        return SlalomPath(t, 0., 0., clear_m=CLEAR, hold_m=HOLD)
    wide = path_for((.80, 1.29, 1.78))
    assert [wide.clear_at(k) for k in range(3)] == [CLEAR] * 3 and wide.hold_at(0) == HOLD
    tight = path_for((.80, 1.22, 1.64))
    assert [tight.clear_at(k) for k in range(3)] == [pytest.approx(.171)] * 3 and tight.hold_at(0) == 0.
    mixed = path_for((.80, 1.27, 1.94))                   # 0,47 и 0,67 м, как 26.12
    assert mixed.clear_at(1) == CLEAR and mixed.hold_at(1) == HOLD
    half = path_for((.80, 1.24, 1.68))                    # 0,44 м: середина между 0,42 и 0,46
    assert half.clear_at(0) == pytest.approx((.171 + CLEAR) / 2) and half.hold_at(0) == pytest.approx(HOLD / 2)


def test_hold_after_block_gives_the_tail_room():
    """Без ровного участка задний угол корпуса проходит в 2–3 см от блока, с ним дальше."""
    without = min(drive_slalom(1, STEPS['0,49 (номинал)'], lag=lag, clear=.171, hold=0.)[1] for lag in (.3, .8))
    shipped = min(drive_slalom(1, STEPS['0,49 (номинал)'], lag=lag)[1] for lag in (.3, .8))
    assert without < .028 and shipped >= without + .008


def test_guard_picks_a_turn_the_node_accepts():
    """Блок спереди слева: поворот влево защита узла остановит, охранник выбирает другой."""
    scan = as_scan(np.array([[.18, .145], [.18, .150], [.185, .145]]))
    assert slalom_scan_fault(scan, math.pi, -.13, .082, .28) == 'obstacle'
    chosen = safe_slalom_turn(scan, -.13, .082, .28)
    assert chosen < .28 and slalom_scan_fault(scan, math.pi, -.13, .082, chosen) is None
    assert safe_slalom_turn(scan, -.13, .082, -.20) == -.20


def test_guard_does_not_hide_a_blocked_path():
    scan = as_scan(np.array([[.15, .0], [.15, .01], [.16, -.01]]))
    assert safe_slalom_turn(scan, -.13, .082, .1) == .1    # выхода нет: решает защита узла
    assert slalom_scan_fault(scan, math.pi, -.13, .082, .1) == 'obstacle'


def mission_at_construction(monkeypatch):
    """Миссия в конце зигзага: пройдено 3,4 м этапа, полоса видна, робот смотрит на запад."""
    monkeypatch.setattr(bibika, 'SimpleNamespace', lambda **kw: NS(**{**kw, 'start_stage': 'bumps'}))
    monkeypatch.setattr(bibika, 'curve_consensus', lambda *_: ((.0, [], [], []), True))
    mission, _, step = fixture()
    mission.exit_tracking = True
    for i in range(7):
        step(i)
    assert mission.stage == 'BUMPS_ZIGZAG'
    return mission


def drive_mission(mission, first, faces, steps=900, lag=.55, lat0=0., heading0=0.):
    """Замкнутый контур: настоящая миссия, сканы по расстановке блоков, простая кинематика."""
    boxes = layout(first, faces)
    world = np.vstack([box_points(*b) for b in boxes])
    polygons = [box_polygon(*b) for b in boxes]
    frame = np.full((480, 640, 3), 220, np.uint8)
    cv2.fillConvexPoly(frame, np.array([[320, 209], [639, 298], [639, 479], [0, 479], [0, 298]]), (65, 65, 65))
    u, lat, heading, rate, speed = 0., lat0, heading0, 0., CFG['slalom_speed']
    pose, twist = mission.od.pose.pose, mission.od.twist.twist
    stages, gap, node_stops = [], 1., 0
    for k in range(steps):
        now = 2. + k * .075
        # Система полосы повёрнута к одометрии на π: робот едет на запад.
        pose.position.x, pose.position.y = -3.40 - u, -lat
        pose.orientation.z, pose.orientation.w = math.sin((math.pi + heading) / 2), math.cos((math.pi + heading) / 2)
        twist.linear.x, twist.angular.z = speed, rate
        axle = to_axle(world, u, lat, heading)
        scan = as_scan(axle)
        v, w = mission.step(frame, scan, NS(speed=speed), now, (0., 0.), None, math.pi)
        stages.append(mission.stage)
        if mission.stage == 'TO_PARKING':
            break
        if mission.stage == 'SLALOM_BOXES':
            node_stops += slalom_scan_fault(scan, math.pi, -.13, v, w) is not None
        gap = min([gap] + [polygon_gap(body_polygon(u, lat, heading), polygon) for polygon in polygons])
        speed = v
        rate += (w - rate) * .075 / lag
        heading += rate * .075
        u += v * math.cos(heading) * .075
        lat += v * math.sin(heading) * .075
    return stages, gap, node_stops, u


@pytest.mark.parametrize('first', [1, -1])
@pytest.mark.parametrize('faces', [(.80, 1.29, 1.78), (.80, 1.27, 1.94)])
def test_mission_enters_by_pair_and_passes_three_blocks(monkeypatch, capsys, first, faces):
    """Через TrackMission.step: ранний вход по паре блоков, объезд, выход к парковке."""
    mission = mission_at_construction(monkeypatch)
    stages, gap, node_stops, u = drive_mission(mission, first, faces, lat0=.06 * first, heading0=-.20 * first)
    assert stages[-1] == 'TO_PARKING' and 'SLALOM_BOXES' in stages
    assert stages.index('SLALOM_BOXES') <= 4              # три скана подряд и вход
    assert node_stops == 0 and gap >= .025
    assert faces[2] + BOX_DEPTH + .30 <= u <= faces[2] + BOX_DEPTH + .60
    out = capsys.readouterr().out
    assert 'СТРОЙКА ПО ПАРЕ БЛОКОВ' in out and ('СПРАВА' if first > 0 else 'СЛЕВА') in out


@pytest.mark.parametrize('first', [1, -1])
def test_mission_late_entry_with_one_block_in_view(monkeypatch, capsys, first):
    """Первый блок уже ближе 0,45 м: пара не принимается, вход по одному блоку, как в BumpLine,
    но дальше та же траектория по измерениям."""
    mission = mission_at_construction(monkeypatch)
    stages, gap, node_stops, _ = drive_mission(mission, first, (.40, .89, 1.38))
    out = capsys.readouterr().out
    assert stages[-1] == 'TO_PARKING' and 'ОБНАРУЖЕНА 1-Я КОРОБКА' in out and 'ПО ПАРЕ' not in out
    assert node_stops == 0 and gap >= .015


def test_real_spacing_exit_is_confirmed_with_margin(monkeypatch, capsys):
    """13:41: блоки в 0,41 / 0,88 / 1,55 м. В BumpLine выход подтверждался за 4 см до предела,
    в 14:12 не подтвердился вовсе («unconfirmed slalom exit»)."""
    mission = mission_at_construction(monkeypatch)
    stages, gap, node_stops, u = drive_mission(mission, 1, (.41, .88, 1.55))
    assert stages[-1] == 'TO_PARKING' and node_stops == 0
    assert u <= 1.55 + BOX_DEPTH + 1.0 - .40              # до предела остаётся не меньше 0,4 м


# ---------------------------------------------------------------- выезд с парковки
def leave_bay(monkeypatch, bay, x):
    """Миссия проходит поиск клетки, въезд, стоянку и задний ход. Возврат на этапе PARK_PIVOT_OUT."""
    from test_bibika import parking_fixture
    mission, drive_step = parking_fixture(monkeypatch, bay)
    drive_step(10, x - .05)
    drive_step(11, x)
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *_: np.array([[1.8, 0.]] * 9, dtype=np.float32))
    step = lambda i, x: drive_step(i + 4, x)
    pose = mission.od.pose.pose
    pose.orientation.z, pose.orientation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
    pose.position.y = .09
    step(9, x + .13)
    pose.position.y = .09 + .46
    step(10, x + .13)
    pose.position.y = .09 + .581
    step(11, x + .13)
    mission.mode = 4
    pose.position.y += .035
    for i in range(12, 39):
        step(i, x + .13)
    mission.mode = 15
    pose.position.y = .08
    step(39, x + .13)
    pose.position.y = .003
    step(40, x + .13)
    assert mission.stage == 'PARK_PIVOT_OUT'
    return mission, step, pose


def set_yaw(mission, yaw_deg, rate=0.):
    pose = mission.od.pose.pose
    pose.orientation.z, pose.orientation.w = math.sin(math.radians(yaw_deg) / 2), math.cos(math.radians(yaw_deg) / 2)
    mission.od.twist.twist.angular.z = rate


def test_pivot_out_waits_for_rotation_to_settle(monkeypatch):
    """13:41: поворот кончился на +1,8° при −0,42 рад/с и ушёл на −22°. Теперь этап не
    кончается, пока робот ещё вращается."""
    mission, step, _ = leave_bay(monkeypatch, 'right', .88)
    set_yaw(mission, 1.8, rate=-.42)                      # курс уже почти восток, но робот крутится
    step(41, 1.01)
    step(42, 1.01)
    assert mission.stage == 'PARK_PIVOT_OUT'
    set_yaw(mission, -2., rate=-.05)                      # вращение затихло
    step(43, 1.01)
    assert mission.stage == 'INNER_TO_GATE'


@pytest.mark.parametrize('bay,x', [('right', .88), ('left', .29)])
def test_overshoot_after_bay_exit_is_not_taken_for_the_hairpin(monkeypatch, bay, x):
    """После выезда курс проваливается вправо на 17–25°. До шпильки ещё больше метра: робот
    должен вернуться к востоку, а не докручивать вправо. За отметкой шпильки правило прежнее."""
    mission, step, _ = leave_bay(monkeypatch, bay, x)
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **k: (0., [(1, 1)], [(2, 2)], [(3, 3)]))
    set_yaw(mission, -2.)
    step(41, x + .13)
    assert mission.stage == 'INNER_TO_GATE'
    i, east = 42, x + .13
    while east < 1.9:                                     # до шпильки: курс −20°, как в 13:41
        east += .06
        set_yaw(mission, -20.)
        _, w = step(i, east)
        i += 1
        assert w >= .15, (east, w)                        # поворот влево, обратно к востоку
    for east in (2.05, 2.15, 2.25):                       # в шпильке прежнее правило: вправо
        set_yaw(mission, -20.)
        _, w = step(i, east)
        i += 1
        assert w <= -.09, (east, w)
    assert mission.stage == 'INNER_TO_GATE'


# ---------------------------------------------------------------- светофор с любой стороны
def light_frame(side, colour):
    frame = np.full((480, 640, 3), 150, np.uint8)
    x = 120 if side == 'left' else 520
    cv2.rectangle(frame, (x - 14, 150), (x + 14, 215), (12, 14, 18), -1)
    if colour:
        y = {'red': 168, 'yellow': 183, 'green': 198}[colour]
        bgr = {'red': (40, 40, 255), 'yellow': (40, 200, 255), 'green': (120, 255, 60)}[colour]
        cv2.circle(frame, (x, y), 5, bgr, -1)
        cv2.circle(frame, (x, y), 2, (255, 255, 235), -1)
    return frame


@pytest.mark.parametrize('lamp_side,setting,starts', [
    ('left', 'left', True), ('right', 'right', True), ('right', 'left', False),
    ('left', 'both', True), ('right', 'both', True)])
def test_start_needs_red_then_green_on_configured_side(lamp_side, setting, starts):
    section = StartSection(light_roi=(.115, .31, .21, .51), stop_frames=3)
    section.track_signal, section.signal_side = True, setting
    t = 1.
    for colour in ['red'] * 6 + ['green'] * 6:
        t += .07
        stage, _, _ = section.step(light_frame(lamp_side, colour), 0., 0., t)
    assert (stage == 'sprint') is starts


def test_full_cycle_waits_through_yellow_and_starts_on_green():
    """Красный, жёлтый, зелёный: на жёлтом стоим, на зелёном едем."""
    section = StartSection(light_roi=(.115, .31, .21, .51), stop_frames=3)
    section.track_signal, section.signal_side = True, 'left'
    t, stages = 1., []
    for colour in ['red'] * 8 + ['yellow'] * 15 + ['green'] * 5:
        t += .07
        stages.append(section.step(light_frame('left', colour), 0., 0., t)[0])
    assert set(stages[:23]) == {'wait_green'}             # красный и весь жёлтый
    assert stages[-1] == 'sprint' and stages.index('sprint') in (25, 26)


@pytest.mark.parametrize('side', ['left', 'right', 'both'])
@pytest.mark.parametrize('sequence', [['green'] * 12, [None] * 12, ['red'] * 12, ['yellow'] * 12,
                                      ['red'] * 6 + ['yellow'] * 6, ['red'] * 6 + [None] * 12,
                                      ['red'] * 6 + ['green'] * 2 + [None] * 6])
def test_no_false_start(side, sequence):
    """Зелёный без запрещающего сигнала, только красный или жёлтый, погасший светофор,
    вспышка зелёного на два кадра: стоим. Жёлтый узел считает запрещающим сигналом."""
    section = StartSection(light_roi=(.115, .31, .21, .51), stop_frames=3)
    section.track_signal, section.signal_side = True, side
    t = 1.
    for colour in sequence:
        t += .07
        stage, speed, _ = section.step(light_frame('left' if side != 'right' else 'right', colour), 0., 0., t)
        assert stage == 'wait_green' and speed == 0.


def spoiled_frame(kind):
    """Кадр без цветного сигнала: пересвеченное белое пятно на месте лампы, тёмный или белый кадр."""
    frame = light_frame('left', None)
    if kind == 'white_at_green':
        cv2.circle(frame, (120, 198), 6, (255, 255, 255), -1)
    elif kind == 'white_at_red':
        cv2.circle(frame, (120, 168), 6, (255, 255, 255), -1)
    elif kind == 'dark':
        frame[:] = 0
    elif kind == 'white':
        frame[:] = 255
    return frame


@pytest.mark.parametrize('name,sequence', [
    ('красный, потом пересвеченное пятно на месте зелёного', ['red'] * 6 + ['white_at_green'] * 12),
    ('пересвеченное пятно на месте красного, потом зелёный', ['white_at_red'] * 6 + ['green'] * 12),
    ('красный, потом камера потеряна: тёмный кадр', ['red'] * 6 + ['dark'] * 12),
    ('красный, потом засветка всего кадра', ['red'] * 6 + ['white'] * 12),
    ('красный целую минуту: по таймеру зелёного не бывает', ['red'] * 860),
    ('жёлтый целую минуту', ['yellow'] * 860),
])
def test_no_start_on_spoiled_frames_or_by_timer(name, sequence):
    """Старт даёт только зелёная лампа после красного или жёлтого. Не пятно, не время."""
    section = StartSection(light_roi=(.115, .31, .21, .51), stop_frames=3)
    section.track_signal, section.signal_side = True, 'left'
    t = 1.
    for item in sequence:
        t += .07
        frame = light_frame('left', item) if item in ('red', 'yellow', 'green') else spoiled_frame(item)
        stage, speed, _ = section.step(frame, 0., 0., t)
        assert stage == 'wait_green' and speed == 0., name


def test_light_search_zones_are_mirrored():
    red_l, green_l = track_light(light_frame('left', 'green'), 'left')
    red_r, green_r = track_light(light_frame('right', 'green'), 'right')
    assert len(green_l) == len(green_r) == 1 and not red_l and not red_r
    assert green_l[0][0] + green_r[0][0] == pytest.approx(640, abs=2)
    assert track_light(light_frame('right', 'green'), 'left') == ([], [])


# ---------------------------------------------------------------- запись кадров и чёрный ящик
def wait_idle(rec, timeout=5.):
    import time
    deadline = time.time() + timeout
    while not rec.idle() and time.time() < deadline:
        time.sleep(.002)


@pytest.mark.parametrize('camera_hz,expected', [(10, 30), (15, 30), (30, 30)])
def test_recorder_writes_frames_and_index(tmp_path, camera_hz, expected):
    """3 с записи при заданных 10 кадрах в секунду и камере 10, 15 и 30 Гц."""
    rec = FrameRecorder(str(tmp_path / 'run'), fps=10., ring_s=2., ring_fps=5.)
    frame = np.full((480, 640, 3), 90, np.uint8)
    for i in range(3 * camera_hz):
        rec.push(frame, 100. + i / camera_hz, 'BUMPS_ZIGZAG', .05, (.1, .0), .09)
        wait_idle(rec)                                    # диск успевает: пропусков быть не должно
    rec.close()
    files = sorted((tmp_path / 'run' / 'camera').glob('*.jpg'))
    rows = (tmp_path / 'run' / 'frames.csv').read_text().strip().splitlines()
    assert expected - 1 <= len(files) <= expected and len(rows) == len(files) + 1
    assert rows[0].startswith('seq,stamp_s,stage') and 'BUMPS_ZIGZAG' in rows[1]
    assert cv2.imread(str(files[0])).shape == (480, 640, 3)
    assert rec.status()['error'] is None and rec.status()['dropped'] == 0


def test_recorder_skips_disk_between_runs(tmp_path):
    """Между заездами на диск ничего не пишется, но последние секунды в памяти есть."""
    rec = FrameRecorder(str(tmp_path / 'run'), fps=10., ring_s=2., ring_fps=5.)
    frame = np.full((480, 640, 3), 90, np.uint8)
    for i in range(30):
        rec.push(frame, 10. + i * .1, 'disarmed', to_file=False)
        wait_idle(rec)
    assert rec.status()['written'] == 0 and len(rec.ring) == 10
    for i in range(10):
        rec.push(frame, 20. + i * .1, 'wait_green', to_file=True)
        wait_idle(rec)
    rec.close()
    assert len(list((tmp_path / 'run' / 'camera').glob('*.jpg'))) == 10


def test_recorder_drops_frames_instead_of_blocking(tmp_path):
    """Диск не успевает: кадры пропускаются и считаются, обработчик кадра не ждёт."""
    import time
    rec = FrameRecorder(str(tmp_path / 'run'), fps=1000., ring_s=2., ring_fps=5.)
    frame = np.full((480, 640, 3), 90, np.uint8)
    started = time.time()
    for i in range(200):
        rec.push(frame, 100. + i * .01, 'x')
    assert time.time() - started < .5
    rec.close()
    status = rec.status()
    assert status['dropped'] > 0 and status['written'] + status['dropped'] <= 200
    assert status['error'] is None


def test_blackbox_keeps_last_seconds(tmp_path):
    rec = FrameRecorder('', ring_s=2., ring_fps=5.)       # запись заезда выключена
    for i in range(60):
        rec.push(np.full((480, 640, 3), i, np.uint8), 50. + i * .1, 'SLALOM_BOXES')
    out = rec.dump('obstacle', {'reason': 'obstacle', 'text': 'проверка'}, str(tmp_path))
    import time
    deadline = time.time() + 3
    while len(list((tmp_path / out.split('/')[-1]).glob('*.jpg'))) < 10 and time.time() < deadline:
        time.sleep(.05)
    folder = tmp_path / out.split('/')[-1]
    assert len(list(folder.glob('*.jpg'))) == 10          # 2 с по 5 кадров
    assert json.loads((folder / 'detail.json').read_text(encoding='utf-8'))['reason'] == 'obstacle'
    assert rec.dump('obstacle', {}, '') is None           # без каталога ничего не пишем


def test_blackbox_adds_seconds_after_the_stop(tmp_path):
    """После остановки в тот же каталог дописываются ещё 4 с: видно, куда робот докатился."""
    import time
    rec = FrameRecorder('', ring_s=2., ring_fps=5.)
    frame = np.full((480, 640, 3), 50, np.uint8)
    for i in range(30):
        rec.push(frame, 50. + i * .1, 'SLALOM_BOXES')
    folder = Path(rec.dump('obstacle', {'reason': 'obstacle'}, str(tmp_path)))
    for i in range(30, 100):                              # ещё 7 с кадров после остановки
        rec.push(frame, 50. + i * .1, 'obstacle')
        wait_idle(rec)
    rec.close()
    deadline = time.time() + 3
    while len(list(folder.glob('[0-9]*.jpg'))) < 10 and time.time() < deadline:
        time.sleep(.05)
    after = sorted(p.name for p in folder.glob('after_*.jpg'))
    assert len(list(folder.glob('[0-9]*.jpg'))) == 10 and len(after) == 20     # 2 с до, 4 с после
    assert after[0].startswith('after_000_53.') and after[-1].startswith('after_019_')


def test_disk_full_switches_recording_off_quietly(tmp_path, monkeypatch):
    """Диск кончился посреди заезда: запись выключается сама, обработчик кадра не падает."""
    notes = []
    rec = FrameRecorder(str(tmp_path / 'run'), fps=10., log=notes.append)
    frame = np.full((480, 640, 3), 90, np.uint8)
    rec.push(frame, 1., 'x')
    wait_idle(rec)
    import builtins
    real_open = builtins.open

    def full(path, mode='r', *args, **kwargs):
        if 'w' in mode and str(path).endswith('.jpg'):
            raise OSError(28, 'No space left on device')
        return real_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', full)
    for i in range(1, 30):
        rec.push(frame, 1. + i * .1, 'x')                 # не бросает исключений
        wait_idle(rec)
    monkeypatch.setattr(builtins, 'open', real_open)
    import time
    deadline = time.time() + 2
    while rec.enabled and time.time() < deadline:
        time.sleep(.02)
    assert not rec.enabled and 'No space left' in rec.status()['error'] and notes
    rec.close()


def test_frame_handler_cost_stays_small(tmp_path):
    """Сжатие JPEG идёт в отдельном потоке: сам вызов из обработчика кадра занимает доли мс."""
    import time
    rec = FrameRecorder(str(tmp_path / 'run'), fps=10.)
    frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    costs = []
    for i in range(60):
        started = time.perf_counter()
        rec.push(frame, 1. + i / 15., 'x', .0, (.1, 0.), .1)
        costs.append(time.perf_counter() - started)
        time.sleep(.004)
    rec.close()
    assert sorted(costs)[len(costs) // 2] < .0005 and max(costs) < .02


def test_recorder_failure_never_reaches_control(tmp_path):
    blocked = tmp_path / 'file'
    blocked.write_text('x')
    notes = []
    rec = FrameRecorder(str(blocked / 'run'), log=notes.append)   # каталог создать нельзя
    assert not rec.enabled and notes
    rec.push(np.zeros((480, 640, 3), np.uint8), 1., 'x')          # не бросает исключение
    rec.push('not an image', 2., 'x')
    rec.close()


# ---------------------------------------------------------------- узел: остановка и её причина
def stopping_node(recorder=None, blackbox_dir='', stop_info=None, reason_scan='obstacle'):
    """Поля узла, которые читает LaneControl.stop. События пишутся по порядку."""
    from time import monotonic
    from autorace_67.node import LaneControl
    events = []
    clock = NS(now=lambda: NS(nanoseconds=5_000_000_000))
    scan = NS(ranges=[2.] * 360, angle_min=-math.pi, angle_increment=math.pi / 180, range_min=.05, range_max=8.)
    scan.ranges[5] = .30                                  # 5° от оси: рамка лидара развёрнута на π
    log = NS(info=lambda text: events.append(('log', text)), warning=lambda text: events.append(('warn', text)))
    node = NS(manage_runtime=True, enabled=True, race_mode=True, bibika=True,
              fault_pub=NS(publish=lambda m: events.append(('fault', m.data))),
              detail_pub=NS(publish=lambda m: events.append(('detail', m.data))),
              publish=lambda *a: events.append(('zero_command', node.race_command)),
              _request_runtime_disable=lambda: events.append(('runtime_off', None)),
              get_clock=lambda: clock, get_logger=lambda: log,
              race=NS(stage='SLALOM_BOXES', stop_info=stop_info, diag={'u': 1.02, 'stage': 'SLALOM_BOXES'}),
              ap_status=NS(mode=15, armed=True, flying=True, failsafe=[]), ap_status_ns=4_900_000_000,
              error=.1, lane_lost_count=0, scan_reason=reason_scan, last_scan=scan, scan_yaw=math.pi,
              race_command=(.082, .2), travel=NS(speed=.08), drive_active=True, resume_state='idle',
              resume_future=None, image_ns=4_950_000_000, scan_ns=4_930_000_000, odom_ns=4_900_000_000,
              operator_seen=monotonic(), recorder=recorder or FrameRecorder(''), blackbox_dir=blackbox_dir,
              last_reason=None, stop_detail=None, ap_command=(.082, .19), ap_command_ns=4_960_000_000,
              motion=MotionWatch())
    node.stop_context = lambda reason: LaneControl.stop_context(node, reason)
    node.front_nearest = lambda: LaneControl.front_nearest(node)
    node.front_count = lambda limit: LaneControl.front_count(node, limit)
    node.report_stop = lambda reason, context: LaneControl.report_stop(node, reason, context)
    return node, events, LaneControl


def test_stop_sends_zero_command_before_any_report():
    node, events, LaneControl = stopping_node()
    LaneControl.stop(node, 'obstacle')
    kinds = [kind for kind, _ in events]
    assert kinds[:3] == ['fault', 'zero_command', 'runtime_off']      # сначала остановка
    assert kinds.index('detail') > kinds.index('runtime_off')         # потом отчёт
    assert events[1] == ('zero_command', (0., 0.)) and not node.enabled and not node.drive_active
    detail = json.loads(dict(events)['detail'])
    assert detail['reason'] == 'obstacle' and detail['text'] == REASON_RU['obstacle']
    assert detail['stage_before'] == 'SLALOM_BOXES' and detail['command'] == [.082, .2]
    assert detail['front_nearest_m_deg'] == [.3, 5.] and detail['front_points_closer_0_5m'] == 1
    assert detail['ap_command'] == [.082, .19] and detail['ap_command_age_s'] == .04    # обе команды
    assert detail['mission']['u'] == 1.02 and detail['ap']['mode'] == 15
    assert detail['age_s'] == {'camera': .05, 'scan': .07, 'odom': .1, 'ap_status': .1}
    assert any(kind == 'log' and text == 'STOP obstacle' for kind, text in events)


def test_stop_detail_names_the_mission_cause():
    info = dict(code='vision_timeout', stage='BUMPS_ZIGZAG', blind_s=2.3, moving_s=2.25, path_m=.21)
    node, events, LaneControl = stopping_node(stop_info=info, reason_scan=None)
    LaneControl.stop(node, 'mission_stop')
    detail = json.loads(dict(events)['detail'])
    assert detail['primary'] == info and 'разметка не видна' in detail['text']
    assert 'BUMPS_ZIGZAG' in detail['text']


def test_repeated_stop_reports_once():
    node, events, LaneControl = stopping_node()
    LaneControl.stop(node, 'obstacle')
    LaneControl.stop(node, 'obstacle')
    LaneControl.stop(node, 'operator')
    assert [kind for kind, _ in events].count('detail') == 1
    assert [e for e in events if e[0] == 'zero_command'] == [('zero_command', (0., 0.))] * 3


def test_broken_report_never_blocks_the_stop():
    node, events, LaneControl = stopping_node()
    node.detail_pub = NS(publish=lambda m: (_ for _ in ()).throw(OSError('диск')))
    LaneControl.stop(node, 'lane_lost')
    assert ('zero_command', (0., 0.)) in events and not node.enabled
    assert any(kind == 'warn' for kind, _ in events)
    node2, events2, _ = stopping_node()
    node2.stop_context = lambda reason: (_ for _ in ()).throw(ValueError('нет данных'))
    LaneControl.stop(node2, 'lane_lost')
    assert ('zero_command', (0., 0.)) in events2 and not node2.enabled


def test_stop_saves_last_frames(tmp_path):
    recorder = FrameRecorder('', ring_s=2., ring_fps=5.)
    for i in range(20):
        recorder.push(np.full((480, 640, 3), 10 * i, np.uint8), 4. + i * .1, 'SLALOM_BOXES')
    node, events, LaneControl = stopping_node(recorder=recorder, blackbox_dir=str(tmp_path))
    LaneControl.stop(node, 'obstacle')
    detail = json.loads(dict(events)['detail'])
    folder = Path(detail['blackbox'])
    assert folder.parent == tmp_path and folder.name.endswith('_obstacle')
    saved = json.loads((folder / 'detail.json').read_text(encoding='utf-8'))
    assert saved['reason'] == 'obstacle' and saved['front_nearest_m_deg'] == [.3, 5.]


@pytest.mark.parametrize('side,ok', [('left', True), ('right', True), ('both', True), ('auto', False)])
def test_light_side_parameter_is_validated(side, ok):
    source = (Path(__file__).parents[1] / 'autorace_67' / 'node.py').read_text(encoding='utf-8')
    assert "side not in ('left', 'right', 'both')" in source and 'self.race.start.signal_side = side' in source
    assert (side in ('left', 'right', 'both')) is ok
    profile = yaml.safe_load((Path(__file__).parents[1] / 'config' / 'robocar10.yaml').read_text())
    assert profile['lane_control']['ros__parameters']['light_side'] == 'left'


# ---------------------------------------------------------------- команда есть, движения нет
def test_motion_watch_names_a_drive_that_does_not_start():
    """Как после каждой паузы 26.12: команда 0,10 дошла до автопилота, робот стоит 4,5 с."""
    watch, events = MotionWatch(), []
    for k in range(120):                                  # 6 с по 50 мс
        t = k * .05
        moving = t >= 4.5
        event = watch.update(t, (.10, 0.), (.10, 0.), .05, .09 if moving else 0., 0.)
        if event:
            events.append((round(t, 2), event['code'], event.get('waited_s')))
    assert events == [(1., 'command_without_motion', 1.), (4.5, 'moving_again', 4.5)]
    assert watch.snapshot()['episodes'] == 1 and watch.snapshot()['worst_s'] == 4.5


def test_motion_watch_names_a_missing_runtime_output():
    """Миссия просит ехать, а /ap/cmd_vel нет, нулевой или устарел: это другая поломка."""
    for ap_command, age in ((None, None), ((0., 0.), .05), ((.10, 0.), 2.)):
        watch = MotionWatch()
        events = [watch.update(k * .05, (.10, 0.), ap_command, age, 0., 0.) for k in range(40)]
        codes = [e['code'] for e in events if e]
        assert codes == ['resume_no_output']
        assert 'runtime' in [e for e in events if e][0]['text']


def test_motion_watch_reports_a_change_of_cause_once():
    watch = MotionWatch()
    codes = []
    for k in range(80):
        delivered = k >= 40                               # через 2 с runtime начал выдавать команду
        event = watch.update(k * .05, (.10, 0.), (.10, 0.) if delivered else None, .05 if delivered else None, 0., 0.)
        if event:
            codes.append(event['code'])
    assert codes == ['resume_no_output', 'command_without_motion'] and watch.episodes == 1


@pytest.mark.parametrize('wanted,v_odom,w_odom', [((0., 0.), 0., 0.), ((.10, 0.), .08, 0.),
                                                  ((.055, .32), 0., .25), ((.02, .05), 0., 0.)])
def test_motion_watch_is_silent_when_nothing_is_wrong(wanted, v_odom, w_odom):
    """Плановая пауза, обычное движение, разворот на месте, команда меньше порога."""
    watch = MotionWatch()
    assert all(watch.update(k * .05, wanted, wanted, .05, v_odom, w_odom) is None for k in range(100))
    assert watch.snapshot()['episodes'] == 0


def test_light_state_for_operator():
    from autorace_67.node import LaneControl
    section = StartSection(light_roi=(.115, .31, .21, .51), stop_frames=3)
    section.track_signal, section.signal_side = True, 'left'
    node = NS(race=NS(start=section))
    assert LaneControl.light_state(node) == dict(stop_seen=False, stop_now=False, green_frames=0, side='left')
    t = 1.
    for colour in ['red'] * 5:
        t += .07
        section.step(light_frame('left', colour), 0., 0., t)
    assert LaneControl.light_state(node)['stop_seen'] and LaneControl.light_state(node)['stop_now']
    for colour in ['green'] * 2:
        t += .07
        section.step(light_frame('left', colour), 0., 0., t)
    assert LaneControl.light_state(node)['green_frames'] == 2


def test_motion_watch_never_stops_the_robot():
    import inspect
    from autorace_67 import motionwatch
    from autorace_67.node import LaneControl
    assert 'stop(' not in inspect.getsource(LaneControl.watch_motion)
    assert 'publish' not in inspect.getsource(motionwatch)


# ---------------------------------------------------------------- тексты причин
def test_stop_text_for_operator():
    text = describe('mission_stop', dict(code='vision_timeout', stage='BUMPS_ZIGZAG', blind_s=5.2,
                                         moving_s=4.5, path_m=.38))
    assert text.startswith('Миссия остановила робота: разметка не видна')
    assert '4.5' in text and 'BUMPS_ZIGZAG' in text
    assert describe('obstacle') == REASON_RU['obstacle']
    assert 'шлагбаум' in describe('mission_stop', dict(code='gate_timeout', waited_s=35.))
    assert describe('unknown_code') == 'unknown_code'


# ---------------------------------------------------------------- финишная шпилька
def finish_fixture(monkeypatch, error):
    """Миссия на этапе TO_FINISH после шлагбаума, камера даёт заданную ошибку полосы."""
    mission, _, step = start_from(monkeypatch, 'finish')
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **k: (error, [(1, 1)], [(2, 2)], [(3, 3)]))
    monkeypatch.setattr(bibika, 'detect_finish_line', lambda *a: None)
    pose = mission.od.pose.pose
    return mission, step, pose


def turn_at(mission, step, pose, yaw_deg, i, x):
    pose.orientation.z, pose.orientation.w = math.sin(math.radians(yaw_deg) / 2), math.cos(math.radians(yaw_deg) / 2)
    return step(i, x)[1]


@pytest.mark.parametrize('yaw_deg,free', [(-120, False), (-60, False), (-25, False), (175, False),
                                          (25, True), (60, True), (95, True)])
def test_hairpin_keeps_left_until_east_then_allows_return(monkeypatch, yaw_deg, free):
    """В шпильке к финишу вправо не уводим, пока курс не дошёл до востока. После перелёта
    (курс левее востока больше чем на 20°) возврат вправо разрешён."""
    mission, step, pose = finish_fixture(monkeypatch, -.40)       # камера просит повернуть вправо
    w = 0.
    for k in range(40):                                           # пройти 1,2 м этапа
        w = turn_at(mission, step, pose, yaw_deg, 7 + k, .031 * k)
    assert mission.stage == 'TO_FINISH'
    assert (w < -.10) if free else (w == pytest.approx(-.06))


def test_finish_line_is_looked_for_only_when_heading_east(monkeypatch):
    """Белую стоп-линию шлагбаума робот видит при курсе на запад. Клетчатый финиш ищется
    только после шлагбаума и только при курсе на восток, поэтому спутать их нельзя."""
    mission, step, pose = finish_fixture(monkeypatch, 0.)
    asked = []
    monkeypatch.setattr(bibika, 'detect_finish_line', lambda *a: asked.append(1) or .25)
    for k in range(80):                                   # 2,5 м на запад и в шпильке
        # Перемещение и курс должны совпадать, иначе тест имитирует езду назад.
        angle = 180 if k < 40 else -100
        pose.position.y += .031 * math.sin(math.radians(angle))
        turn_at(mission, step, pose, angle, 7+k,
                pose.position.x + .031 * math.cos(math.radians(angle)))
        assert mission.stage == 'TO_FINISH'
    assert not asked
    for k in range(80, 86):                               # курс на восток: теперь финиш ищем
        turn_at(mission, step, pose, 0, 7+k, pose.position.x + .031)
    assert asked


# ---------------------------------------------------------------- шлагбаум
# Точки лидара в системе робота (вперёд, влево), метры. Сняты с записи 26.12 13:41 через
# 2 с после остановки у стоп-линии: флажок опущенной стрелы и неподвижный предмет слева.
FLAG_1341 = [(.51, -.11), (.51, -.10), (.50, -.09), (.50, -.09), (.50, -.08), (.50, -.08),
             (.50, -.07), (.51, -.07), (.51, -.06), (.51, -.06), (.51, -.05)]
SIDE_1341 = [(.61, .31), (.60, .32), (.60, .33), (.60, .33), (.60, .34), (.59, .35), (.59, .35), (.59, .36)]
FAR = [(1.5, .0), (1.5, .05), (1.5, -.05)]                 # стены дальше по ходу: лидар работает
STAND = (-.238, .66)                                        # стойка стрелы по регламентной модели


def flag(side=.095, ahead=.66, n=11):
    """Флажок 5 см шириной. По умолчанию как в регламентной модели трассы: слева в 9,5 см."""
    return [(ahead, side + .005 * (k - (n - 1) / 2)) for k in range(n)]


def boom_trace(angle_deg, side=.095, ahead=.66):
    """След поднимающейся стрелы в плоскости лидара (стойка справа, флажок в 0,333 м от неё)."""
    a = math.radians(angle_deg)
    pivot = side - .333
    if angle_deg < 17:
        return flag(side - (.333 - .333 * math.cos(a)), ahead)
    reach = .106 / math.tan(a) if angle_deg < 89 else 0.
    return [(ahead, pivot + reach - .004), (ahead, pivot + reach + .004)]


def wait_at_gate(monkeypatch, red, scan, steps=60, camera_only=False, far=FAR):
    """Робот подъезжает к шлагбауму и ждёт. red(t) — красных пикселей, scan(t) — точки лидара.

    t — секунды от остановки (до неё t = 0). Возвращает миссию, время ожидания и команду.
    """
    mission, _, step = start_from(monkeypatch, 'gate')
    mission.cfg['gate_camera_only_open'] = camera_only
    now = {'t': 0.}
    monkeypatch.setattr(bibika, 'detect_white_stopline', lambda *a: (True, 1., 6))
    monkeypatch.setattr(bibika, 'detect_gate_bar', lambda *a: (red(now['t']), 10))
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **k: (0., [(1, 1)], [(2, 2)], [(3, 3)]))
    monkeypatch.setattr(bibika, 'scan_points_robot',
                        lambda *a: np.array(list(scan(now['t'])) + list(far), dtype=float).reshape(-1, 2))
    x, i, waited = 0., 7, None
    seen = []
    for k in range(steps * 10):
        if mission.stage == 'gate_wait':
            mission.mode = 4
            waited = i if waited is None else waited
            now['t'] = (i - waited) * .1
        else:
            mission.mode = 15
            # В этой фикстуре нулевой мировой курс соответствует западу трассы.
            x += .03 if waited is None else 0.
        command = step(i, x)
        i += 1
        seen.append(mission.stage)
        if waited is not None and (mission.stage != 'gate_wait' or i - waited >= steps):
            return mission, now['t'], command
    raise AssertionError(('до ожидания у шлагбаума не дошёл', seen[-1]))


@pytest.mark.parametrize('name,red,scan', [
    ('13:41: флажок справа от оси, красного 200', lambda t: 200, lambda t: FLAG_1341 + SIDE_1341),
    ('регламентная расстановка: флажок слева в 9,5 см на 0,66 м', lambda t: 200, lambda t: flag()),
    ('лидар флажок не видит, красного 200', lambda t: 200, lambda t: []),
    ('красное пропало, лидар ещё видит флажок', lambda t: 200 if t < 2 else 0, lambda t: flag()),
    ('закрытую стрелу не видел никто', lambda t: 0, lambda t: []),
    ('фон слегка красный, стрелу не видел никто', lambda t: 60, lambda t: SIDE_1341),
    ('красное было и пропало, лидар флажка не видел', lambda t: 650 if t < 3 else 40, lambda t: []),
    ('стрела встала на 35°: её след в коридоре корпуса', lambda t: 200,
     lambda t: flag() if t < 3 else boom_trace(35)),
    ('в коридоре корпуса осталась одна точка', lambda t: 200, lambda t: flag() if t < 3 else [(.55, .02)]),
    ('флажок на месте, красное пропало, у стойки что-то видно', lambda t: 200 if t < 3 else 0,
     lambda t: flag() + [(STAND[1], STAND[0])] * 2),
    ('предмет мелькнул на 0,3 с и исчез: стрела не подтверждена', lambda t: 0,
     lambda t: flag() if t < .3 else []),
])
def test_closed_or_unknown_gate_keeps_the_robot_standing(monkeypatch, name, red, scan):
    """Нет подтверждения открытия — нет проезда. В том числе по одному пропаданию красного."""
    mission, _, command = wait_at_gate(monkeypatch, red, scan)
    assert mission.stage == 'gate_wait' and command == (0., 0.), name


@pytest.mark.parametrize('name,red,scan,window', [
    ('как в 13:41: флажок и красное пропали вместе', lambda t: 200 if t < 4 else 0,
     lambda t: (FLAG_1341 if t < 4 else []) + SIDE_1341, (4.3, 5.0)),
    ('люди в красном, подъём подтверждён движением стрелы', lambda t: 300,
     lambda t: boom_trace(min(90., max(0., (t-4.)*75))), (4.9, 5.6)),
    ('камера стрелу не видит, лидар видит подъём', lambda t: 30,
     lambda t: boom_trace(min(90., max(0., (t-4.)*75))), (4.9, 5.6)),
    ('поднятая стрела видна лидару у стойки, вне коридора корпуса', lambda t: 200 if t < 4 else 0,
     lambda t: flag() if t < 4 else [(STAND[1], STAND[0] - .004), (STAND[1], STAND[0] + .004)], (4.3, 5.0)),
    ('подъём за 1,2 с: след стрелы проходит через коридор корпуса', lambda t: 200 if t < 4 else 0,
     lambda t: boom_trace(min(90., max(0., (t - 4.) / 1.2 * 90.))), (4.9, 5.6)),
])
def test_raised_gate_lets_the_robot_go(monkeypatch, name, red, scan, window):
    """Лидар видел флажок опущенной стрелы, потом его место и коридор корпуса пусты 4 скана."""
    mission, waited, _ = wait_at_gate(monkeypatch, red, scan, steps=80)
    assert mission.stage == 'TO_FINISH' and window[0] <= waited <= window[1], (name, waited)


def test_empty_scan_is_not_an_open_gate(monkeypatch):
    """Флажок был и пропал, но лидар не видит вообще ничего: это отказ лидара, а не подъём."""
    scan = lambda t: flag() + FAR if t < 3 else []
    mission, _, command = wait_at_gate(monkeypatch, lambda t: 0, scan, far=[])
    assert mission.stage == 'gate_wait' and command == (0., 0.)
    assert mission.diag['gate_lidar_saw_closed'] is True and mission.diag['gate_lidar_alive'] is False


def test_flag_off_the_lane_axis_is_still_the_closed_boom(monkeypatch):
    """BumpLine искал флажок в ±6,5 см и до 0,58 м. В регламентной расстановке он в 7–12 см
    слева на 0,66 м, 26.12 в 13:41 — в 5–11 см справа: в старый коридор попадал только край."""
    for points in (flag(), FLAG_1341):
        in_old_box = [p for p in points if .06 <= p[0] <= .58 and abs(p[1]) <= .065]
        assert len(in_old_box) < len(points) / 2
        mission, _, _ = wait_at_gate(monkeypatch, lambda t: 200, lambda t: points, steps=30)
        assert mission.diag['gate_lidar_saw_closed'] is True
        assert mission.diag['gate_flag_points'] == len(points)
        assert mission.diag['gate_body_points'] >= 5


def test_lidar_stops_before_an_off_axis_flag_when_the_stop_line_is_missed(monkeypatch):
    """Камера стоп-линию не увидела. Флажок в 9,5 см от оси останавливает робота так, что нос
    (4,8 см перед осью) остаётся до линии (38 см до стрелы). В BumpLine коридор ±6,5 см этот
    флажок не видел, и первым срабатывал аварийный бампер в 0,24 м — заезд на этом кончался."""
    travelled = {'x': 0.}
    mission, _, step = start_from(monkeypatch, 'gate')
    monkeypatch.setattr(bibika, 'detect_white_stopline', lambda *a: (False, 0., 0))
    monkeypatch.setattr(bibika, 'detect_gate_bar', lambda *a: (0, 0))
    monkeypatch.setattr(bibika, 'detect_lane_road', lambda *a, **k: (0., [(1, 1)], [(2, 2)], [(3, 3)]))
    monkeypatch.setattr(bibika, 'scan_points_robot',
                        lambda *a: np.array(flag(ahead=3.20 - travelled['x']) + [(4., 0.), (4., .1)]))
    for i in range(7, 140):
        travelled['x'] = .03 * (i - 7)
        step(i, travelled['x'])
        if mission.stage != 'INNER_TO_GATE':
            break
    assert mission.stage == 'gate_wait'
    assert .38 + .048 < 3.20 - travelled['x'] <= CFG['gate_lidar_stop_m']


def test_camera_only_opening_is_an_explicit_choice(monkeypatch):
    """Флажок лидару не виден. По умолчанию робот стоит, с gate_camera_only_open едет по камере."""
    red, scan = (lambda t: 650 if t < 4 else 40), (lambda t: [])
    mission, _, command = wait_at_gate(monkeypatch, red, scan)
    assert mission.stage == 'gate_wait' and command == (0., 0.)
    mission, waited, _ = wait_at_gate(monkeypatch, red, scan, steps=80, camera_only=True)
    assert mission.stage == 'TO_FINISH' and 4.2 <= waited <= 5.2
    # И с разрешением: красный фон без спада красного не открывает.
    mission, _, command = wait_at_gate(monkeypatch, lambda t: 300, scan, camera_only=True)
    assert mission.stage == 'gate_wait' and command == (0., 0.)
    # И с разрешением: красное пропало, но в коридоре корпуса что-то стоит.
    mission, _, command = wait_at_gate(monkeypatch, red, lambda t: [(.5, .0)], camera_only=True)
    assert mission.stage == 'gate_wait' and command == (0., 0.)


def test_gate_watch_keeps_the_place_where_the_flag_stood():
    """Место флажка запоминается, пока стрела опущена, и не «уезжает» вместе с её подъёмом."""
    from autorace_67.gate import GateWatch
    watch = GateWatch(CFG)
    for k in range(20):                                   # 2 с стоим перед опущенной стрелой
        assert watch.update(np.array(flag() + FAR), settled=k >= 14) is False
    assert watch.saw_closed and watch.seen >= CFG['gate_flag_seen_scans']
    place = watch.place.copy()
    for angle in (5, 10, 20, 30, 45):                     # стрела пошла вверх: след в коридоре корпуса
        assert watch.update(np.array(boom_trace(angle) + FAR)) is False
        assert np.allclose(watch.place, place) and watch.open_streak == 0
    # На 60° след стрелы уже у стойки, вне коридора корпуса: с этого скана идёт счёт.
    opened = [watch.update(np.array(boom_trace(angle) + FAR)) for angle in (60, 75, 90, 90, 90)]
    assert opened == [False, False, False, True, True]
    assert watch.diag()['gate_lidar_saw_closed'] is True


def test_gate_timeout_names_what_was_missing(monkeypatch):
    mission, _, step = start_from(monkeypatch, 'gate')
    text = describe('mission_stop', dict(code='gate_timeout', stage='gate_wait', waited_s=35.0,
                                         saw_closed=False, saw_red=True))
    assert 'шлагбаум не открылся за 35.0 с' in text and 'лидар флажок опущенной стрелы не видел' in text
    assert 'камера красное видела' in text
    stuck = describe('mission_stop', dict(code='gate_timeout', waited_s=35.0, saw_closed=True, body_points=3))
    assert 'лидар видел опущенную стрелу' in stuck and 'в коридоре корпуса осталось точек: 3' in stuck
    still = describe('mission_stop', dict(code='gate_timeout', waited_s=35.0, saw_closed=True, body_points=0))
    assert 'флажок с места не ушёл' in still


def test_boom_stuck_halfway_ends_with_a_named_timeout(monkeypatch):
    """Стрела встала на 35°: робот стоит весь тайм-аут и называет причину, а не едет."""
    mission, _, command = wait_at_gate(monkeypatch, lambda t: 200,
                                       lambda t: flag() if t < 3 else boom_trace(35), steps=400)
    assert mission.stage == 'mission_stop' and command == (0., 0.)
    info = mission.stop_info
    assert info['code'] == 'gate_timeout' and info['saw_closed'] is True and info['body_points'] == 2
    assert 34.9 <= info['waited_s'] <= 35.2


def test_gate_settings_match_the_real_scans_of_1341():
    """Числа из повтора реальных сканов 13:41 (tools/replay_gate.py): флажок 9–11 точками
    в 5–11 см справа от оси на 0,50–0,54 м; в старый коридор ±6,5 см попадало 2–9 точек."""
    assert CFG['gate_open_scans'] == 4 and CFG['gate_camera_only_open'] is False
    assert CFG['gate_wait_timeout_s'] == 35.0
    assert CFG['gate_flag_half_m'] >= .12 + .05 and CFG['gate_flag_x_max_m'] >= .38 + .40 + .048
    assert .11 < CFG['gate_body_half_m'] <= CFG['gate_flag_half_m']


@pytest.mark.parametrize('side', [-1, 1])
def test_box_rear_corner_prefers_straight_when_front_is_clear(side):
    from autorace_67.control import box_sweep_blocked
    scan = as_scan(np.array([[-.194 - i*.005, side*.118] for i in range(18)]))
    pts = bibika.scan_points_robot(scan)
    assert box_sweep_blocked(pts, .082, -.30*side)
    assert not box_sweep_blocked(pts, .082, 0.)
    # 118 mm is inside the planning margin. Verify the actual mission stop below.
    wider = as_scan(np.array([[-.194 - i*.005, side*.127] for i in range(18)]))
    assert box_sweep_blocked(bibika.scan_points_robot(wider), .082, -.30*side)
    assert safe_slalom_turn(wider, -.13, .082, -.30*side) == 0.
    assert box_sweep_blocked(np.array([[-.20, side*.105]]), .082, 0.)


@pytest.mark.parametrize('sign', [-1, 1])
def test_close_transition_slowdown_releases(monkeypatch, sign):
    m = mission_at_construction(monkeypatch)
    orig = bibika.safe_slalom_turn
    requested = []
    def collect(scan, laser_x, linear, turn):
        requested.append(linear)
        return orig(scan, laser_x, linear, turn)
    monkeypatch.setattr(bibika, 'safe_slalom_turn', collect)
    stages, gap, trips, _ = drive_mission(m, sign, (.8, 1.20, 1.60))
    assert stages[-1] == 'TO_PARKING' and gap > .008 and not trips
    assert min(requested) == CFG['slalom_turn_speed']
    assert requested[0] == requested[-1] == CFG['slalom_speed']


@pytest.mark.parametrize('side', [-1, 1])
def test_corner_probe_cannot_publish_unsafe_arc(monkeypatch, side):
    m, _, step = start_from(monkeypatch, 'slalom')
    scan = as_scan(np.array([[-.194 - i*.005, side*.118] for i in range(18)]))
    pts = bibika.scan_points_robot(scan)
    chosen = safe_slalom_turn(scan, -.13, .082, -.30*side)
    m.sequence = iter([('SLALOM_BOXES', .082, chosen)])
    monkeypatch.setattr(bibika, 'scan_points_robot', lambda *a: pts)
    with pytest.raises(RuntimeError, match='slalom swept corner blocked'):
        step(9)
    assert m.stop_info['stage'] == 'SLALOM_BOXES'


@pytest.mark.parametrize('side', [-1, 1])
def test_last_box_spacing_jump_needs_two_distinct_scans(side):
    t = BoxTracker(side)
    for k in (0, 1):
        for _ in range(2):
            t.seed(k, .70 + .405*k, -.098*t.sign[k])
    p = box_points(1.725 + BOX_DEPTH/2, -.188*side)
    scan = object()
    t.update(scan, p, .60)
    t.update(scan, p, .60)
    assert not t.known(2) and not t.face[2]
    t.update(object(), p * np.array([1., -1.]), .61)
    assert not t.face[2]
    t.update(object(), p, .62)
    assert not t.face[2]
    t.update(object(), p, .63)
    assert t.known(2) and t.face_u(2) == pytest.approx(1.725, abs=.015)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('b,c', [(.38,.38), (.38,.49), (.49,.38), (.67,.38)])
def test_short_slalom_intervals(monkeypatch, sign, b, c):
    m = mission_at_construction(monkeypatch)
    stages, gap, trips, u = drive_mission(m, sign, (.8, .8+b, .8+b+c))
    assert stages[-1] == 'TO_PARKING' and gap > .008 and not trips
    assert u > .8+b+c+BOX_DEPTH+.231


@pytest.mark.parametrize('sign', [-1, 1])
def test_short_slalom_rejects_lateral_pinch(sign):
    t = BoxTracker(sign)
    for _ in range(5):
        t.seed(0, .8, -.08*sign)
        t.seed(1, 1.18, .08*sign)
    assert t.too_tight(0)
    t.edge[0] = [.10*sign]*5
    t.edge[1] = [-.10*sign]*5
    assert t.too_tight(0)


def test_pair_history_counts_new_lidar_frames_only():
    t = BoxTracker(1)
    t.seed(0, .8, -.098)
    points = np.vstack([box_points(*b) for b in layout(1, (.8, 1.18, 1.56))])
    for n in (1, 1, 2, 1, 3, 4, 5):
        t.update(NS(header=NS(stamp=NS(sec=10, nanosec=n))), points, .1)
    assert len(t.pairs[0]) == 5
    assert t.measured_step(0) == pytest.approx(.38, abs=.005)
    assert not t.too_tight(0)
