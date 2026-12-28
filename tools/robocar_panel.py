#!/usr/bin/env python3
"""Robocar 10 Operator Panel — simple web UI to couple stack, Pixhawk, and race start."""

from functools import wraps
import argparse
import os
import secrets
import signal
from drive_guard import DriveGuard
from odom_cache import Cache, TTL, fingerprint, read_settings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
import webbrowser

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent

STAGE_RU = {
    "SPRINT_STRIPES": "Спринт до полос", "5 полос": "Пауза на 5 полосах",
    "BUMPS_ZIGZAG": "Неровности и зигзаг",
    "SLALOM_INIT": "Вход на стройку", "SLALOM_BOXES": "Объезд коробок",
    "SLALOM_RECOVER": "Выход из тупика",
    "TO_PARKING": "Разворот после коробок", "PARK_SEARCH": "Поиск парковки",
    "PARK_PIVOT_IN": "Поворот в клетку", "PARK_DRIVE_IN": "Заезд на парковку",
    "Парковка": "Выдержка на парковке", "PARK_REVERSE": "Выезд с парковки",
    "PARK_PIVOT_OUT": "Выход на полосу",
    "INNER_TO_GATE": "Мимо парковки к шлагбауму", "gate_wait": "Ожидание шлагбаума",
    "TO_FINISH": "К финишу",
    "mission_stop": "Остановка алгоритма трассы",
    'disarmed': 'Выключен (ожидание)',
    'waiting_for_enable': 'Ожидает нажатия СТАРТ',
    'waiting_for_light': 'Ожидание светофора',
    'wait_green': 'Ждёт зелёный сигнал светофора',
    'sprint': 'Стартовый разгон',
    'brake_hold': 'Торможение и выдержка 1,5 с',
    'brake_complete': 'Старт пройден',
    'brake_missed': 'Промах зоны торможения',
    'lane_to_construction': 'Движение по полосе к стройке',
    'construction_search': 'Поиск блоков стройки',
    'construction_shift': 'Перестроение на стройке',
    'construction_bypass': 'Объезд препятствия',
    'parking_search': 'Поиск свободной парковки',
    'parking_enter': 'Заезд на парковку',
    'parking_hold': 'Выдержка на парковке 2,5 с',
    'lane_only': 'Движение по полосе',
    'parking_align': 'Выравнивание перед парковкой',
    'parking_turn_in': 'Поворот к парковочной клетке',
    'parking_reverse': 'Выезд задним ходом',
    'parking_turn_out': 'Возврат на полосу',
    'stop_unconfirmed': 'Остановка привода не подтверждена',
    'parking_skipped': 'Парковка пропущена',
    'GATE_APPROACH': 'Подъезд к шлагбауму',
    'GATE_WAIT': 'Ожидание открытия шлагбаума',
    'GATE_PASS': 'Проезд под шлагбаумом',
    'FINISH_APPROACH': 'Движение к финишу',
    'FINISH_CROSS': 'Пересечение финиша',
    'FINISH_STOP': 'Остановка на финише',
    'FINISHED': 'Финиш! Трасса пройдена',
    'finished': 'Финиш! Трасса пройдена',
    'time_limit': 'Лимит времени 240 с',
    'finish_unconfirmed': 'Стоп · положение на финише не подтверждено',
    'operator': 'Остановлен оператором',
    'obstacle': 'СТОП: препятствие спереди',
    'lane_lost': 'СТОП: потеряна разметка',
    'camera_stale': 'СТОП: нет кадров камеры',
    'scan_stale': 'СТОП: нет данных лидара',
    'odom_stale': 'СТОП: нет одометрии',
    'autopilot_not_ready': 'СТОП: Pixhawk не готов (Arm/Safety)',
    'operator_timeout': 'СТОП: потерян пульс оператора (Wi-Fi)',
    'restart_stack_required': 'Нужен перезапуск стека для новой попытки',
    'ap_status_stale': 'СТОП: устарел статус Pixhawk',
    'runtime_timeout': 'СТОП: таймаут ответа runtime',
    'mode_timeout': 'СТОП: не подтверждён переход в Guided',
    'resume_interrupted': 'СТОП: прервано возобновление движения',
    'guided_switch_failed': 'СТОП: отказ переключения в Guided',
    'runtime_enable_failed': 'СТОП: отказ включения robocar_runtime',
    'camera_obscured': 'СТОП: камера закрыта или пустой кадр',
    'camera_pitch': 'Не подтверждён наклон камеры по стартовой разметке',
    'camera_stamp': 'СТОП: сбой меток времени камеры',
    'invalid_command': 'СТОП: некорректная команда скорости',
    'mission_error': 'СТОП: проверка миссии не выполнена',
    'rear_obstacle': 'СТОП: препятствие сзади при движении назад',
    'scan_invalid': 'СТОП: недостоверные данные лидара спереди',
    'camera_missing': 'Нет кадров камеры', 'scan_missing': 'Нет сканов лидара',
    'odom_missing': 'Нет одометрии',
    'runtime_service_error': 'СТОП: ошибка сервиса runtime',
    'mode_service_unavailable': 'СТОП: сервис режима Pixhawk недоступен',
    'runtime_service_unavailable': 'СТОП: сервис runtime недоступен',
}


def reason_ru(code):
    """Русский текст причины. Тот же словарь, что в узле, с запасным вариантом."""
    try:
        from autorace_67.reasons import REASON_RU
        if code in REASON_RU:
            return REASON_RU[code]
    except ImportError:
        pass
    return STAGE_RU.get(code, code)

MODE_RU = {
    0: 'Manual (0)',
    4: 'Hold (4)',
    10: 'Auto (10)',
    15: 'Guided (15)',
}


class RateTracker:
    def __init__(self):
        self.times = []
        self.last = 0.0

    def hit(self):
        now = time.monotonic()
        self.last = now
        self.times.append(now)
        cutoff = now - 2.0
        while self.times and self.times[0] < cutoff:
            self.times.pop(0)

    def hz(self):
        now = time.monotonic()
        if not self.last or now - self.last > 1.5 or len(self.times) < 2:
            return 0.0
        span = self.times[-1] - self.times[0]
        return round((len(self.times) - 1) / span, 1) if span > 0 else 0.0

    def age(self):
        return round(time.monotonic() - self.last, 2) if self.last else None


def serialize_demo(action):
    """Serialize demo transitions only. A physical STOP must never wait on START."""
    @wraps(action)
    def wrapped(self, *args, **kwargs):
        if self.demo:
            with self._demo_lock:
                return action(self, *args, **kwargs)
        return action(self, *args, **kwargs)
    return wrapped


def serialize_setup(action):
    """Keep stack operations and the 50 cm roll mutually exclusive across tabs.
    The emergency stop and the watchdog do not take this lock.
    """
    @wraps(action)
    def wrapped(self, *args, **kwargs):
        if not self.setup_lock.acquire(blocking=False):
            message = 'Идёт замер или переключение системы. Дождитесь завершения.'
            return dict(ok=False, reason=message, message=message)
        try:
            with self.lock:
                self.state['setup_action'] = action.__name__
            return action(self, *args, **kwargs)
        finally:
            with self.lock:
                self.state['setup_action'] = None
            self.setup_lock.release()
    return wrapped


class RobotController:
    def __init__(self, demo=False, domain_id=23, pulse_timeout=1.5):
        self.reset_required = False
        self.demo = demo
        self.guard = DriveGuard(self.snapshot, self.log, pulse_timeout=pulse_timeout)
        self.setup_lock = threading.Lock()
        self.odom_lock = threading.Lock()
        self.token = secrets.token_urlsafe(32)
        self.domain_id = domain_id
        self.lock = threading.Lock()
        self.logs = []
        self.state = {
            'demo': demo,
            'stack_running': False,
            'windows': [],
            'verified_ekf': False,
            'race_mode': True,
            'ap': {'connected': False, 'mode': None, 'armed': False, 'flying': False, 'failsafe': []},
            'sensors': {
                'camera_hz': 0.0,
                'scan_hz': 0.0,
                'odom_hz': 0.0,
                'distance_m': 0.0,
                'speed_mps': 0.0,
            },
            'stage': 'disarmed',
            'busy': False,
            'dead_windows': [],
            'missing_windows': [],
            'odom_test': None,
            'setup_action': None,
            # Первичная причина последней остановки и состояние записи кадров.
            'stop_detail': None,
            'record': None,
            'light': None,
            'motion': None,
            'gate': None,
            'start_pitch': None,
        }
        self._cam = RateTracker()
        self._scan = RateTracker()
        self._odom = RateTracker()
        self._odom_prev = None
        self._demo_lock = threading.RLock()
        self._demo_thread = None
        self._demo_stop = threading.Event()
        self.cache = None
        self.ap_offset = None
        self.signature = None
        self.restore_pending = False
        if not demo:
            self.cache = Cache(Path.home() / '.local/state/robocar10/odom-v1.json',
                               Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            self.restore_pending = self.cache.path.is_file()
            self._start_ros_listener()
            self._start_tmux_poller()
        self.log('Панель оператора готова.' + (' (ДЕМО-РЕЖИМ без робота)' if demo else ''))

    def log(self, msg):
        ts = time.strftime('%H:%M:%S')
        with self.lock:
            self.logs.append(f'[{ts}] {msg}')
            if len(self.logs) > 80:
                self.logs = self.logs[-80:]

    def handle_stop_detail(self, text):
        """Узел публикует JSON один раз на остановку: общая причина и первичная."""
        try:
            data = json.loads(text)
            keep = {k: data.get(k) for k in ('reason', 'text', 'primary', 'stage_before',
                                              'front_nearest_m_deg', 'v_odom', 'blackbox')}
        except (ValueError, AttributeError):
            return
        with self.lock:
            self.state['stop_detail'] = keep
        where = f" (этап {keep['stage_before']})" if keep.get('stage_before') else ''
        self.log('Первичная причина остановки: ' + str(keep.get('text')) + where)
        if keep.get('blackbox'):
            self.log('Последние кадры камеры сохранены: ' + str(keep['blackbox']))

    def handle_diag(self, text):
        try:
            data = json.loads(text)
            record = {'frames': data.get('frames'), 'dropped': data.get('dropped'), 'launches': data.get('launches')}
            if data.get('record_error'):
                record['error'] = str(data['record_error'])
            if 'record_enabled' in data:
                record['enabled'] = data['record_enabled']
            light = data.get('light') if isinstance(data.get('light'), dict) else None
            motion = data.get('motion') if isinstance(data.get('motion'), dict) else None
            gate = {k: data[k] for k in ('gate_lidar_saw_closed', 'gate_flag_points', 'gate_flag_side_m',
                                         'gate_body_points', 'gate_lidar_alive', 'gate_lift_confirmed',
                                         'gate_right', 'gate_rise', 'gate_high_tip', 'gate_flag_place_busy',
                                         'gate_open_streak') if k in data} or None
        except (ValueError, AttributeError):
            return
        with self.lock:
            self.state['record'] = record
            self.state['light'] = light
            self.state['motion'] = motion
            self.state['gate'] = gate
            pitch = data.get('start_pitch')
            self.state['start_pitch'] = (dict(pitch, received=time.monotonic())
                                         if isinstance(pitch, dict) else None)

    @staticmethod
    def hint(stage, light, motion, gate=None):
        """Подсказка оператору по данным узла. Ничем не управляет."""
        if stage == 'gate_wait' and gate:
            if not gate.get('gate_lidar_alive', True):
                return 'Шлагбаум: лидар не видит ничего дальше по ходу. Проезд открыт не будет'
            if gate.get('gate_lidar_saw_closed'):
                side = gate.get('gate_flag_side_m')
                where = '' if side is None else f", {abs(side) * 100:.0f} см {'слева' if side > 0 else 'справа'} от оси"
                if gate.get('gate_flag_points') or gate.get('gate_body_points'):
                    return (f"Шлагбаум: лидар видит флажок опущенной стрелы ({gate.get('gate_flag_points', 0)} точек{where}). "
                            'Жду подтверждения подъёма и свободного коридора')
                if gate.get('gate_lift_confirmed') is False:
                    return 'Флажок пропал из сканов. Подъём стрелы не подтверждён, остаюсь в Hold'
                return 'Шлагбаум: флажок ушёл, коридор корпуса пуст — подтверждаю открытие'
            return ('Шлагбаум: лидар флажок опущенной стрелы НЕ видит. Без него проезд открыт не будет '
                    '(тайм-аут 35 с)')
        if stage == 'wait_green' and light:
            side = {'left': 'слева', 'right': 'справа', 'both': 'с обеих сторон'}.get(light.get('side'), '')
            if light.get('other_side'):
                other = 'справа' if light['other_side'] == 'right' else 'слева'
                return (f'В профиле светофор {side}. Вижу сигнал {other}. '
                        'Проверьте кадр и положение на старте. Сторона автоматически не меняется.')
            if light.get('stop_seen'):
                return f'Светофор {side}: красный или жёлтый распознан, жду зелёный в том же месте'
            return (f'Светофор {side}: красный или жёлтый пока НЕ распознан. Зелёный без него принят не будет: '
                    'проверьте сторону светофора и что он в кадре')
        if motion and motion.get('state') in ('resume_no_output', 'command_without_motion') \
                and (motion.get('waited_s') or 0) >= 1.0:
            text = {'resume_no_output': 'миссия просит ехать, а на выходе runtime команды нет',
                    'command_without_motion': 'в /ap/cmd_vel есть команда, одометрия не показывает движения'}[motion['state']]
            return f"Нет движения {motion['waited_s']:.1f} с: {text}"
        return ''

    def snapshot(self):
        # The watchdog calls snapshot while holding guard.lock. Never invert that order.
        age = self.guard.pulse_age_ms()
        with self.lock:
            snap = json.loads(json.dumps(self.state))
            if not self.demo:
                snap['fresh'] = all(r.hz() >= 5 and r.age() is not None and r.age() < .4
                                    for r in (self._cam, self._scan, self._odom))
                snap['ap']['connected'] = time.monotonic() - snap['ap'].get('received', -10) < 1.25
                snap['sensors']['camera_hz'] = self._cam.hz()
                snap['sensors']['scan_hz'] = self._scan.hz()
                snap['sensors']['odom_hz'] = self._odom.hz()
            if self.reset_required:
                snap['stage'] = 'stop_unconfirmed'
                if not snap['ap']['connected']:
                    snap['ap'].update(armed=None, flying=None, mode=None)
            pitch = snap.get('start_pitch')
            if self.demo or not (snap['verified_ekf'] and snap['race_mode']):
                snap['start_pitch'] = None
            elif (not pitch or time.monotonic()-pitch['received'] > 1.
                  or not snap['fresh']):
                snap['start_pitch'] = dict(ready=False, reason='stale')
            elif pitch.get('reason') == 'fixed' and pitch.get('row') == 199.0:
                snap['fixed_horizon_px'] = pitch['row']
                snap['start_pitch'] = None
            stage = snap['stage']
            snap['stage_ru'] = STAGE_RU.get(stage, stage)
            # Первичная причина показывается, пока стадия — та самая остановка.
            detail = snap.get('stop_detail')
            snap['cause_ru'] = str(detail.get('text') or '') if detail and stage == detail.get('reason') else ''
            snap['hint_ru'] = self.hint(stage, snap.get('light'), snap.get('motion'), snap.get('gate'))
            if self.guard.unexpected_arm:
                snap['stage_ru'] = 'АВАРИЯ · внеплановый Armed · отключите тягу'
            elif not self.demo and not snap['ap']['connected'] and snap['windows']:
                snap['stage_ru'] = 'Нет связи с Pixhawk · стоп не подтверждён'
            mode = snap['ap']['mode']
            snap['ap']['mode_ru'] = MODE_RU.get(mode, str(mode) if mode is not None else '—')
            ttl = max(0, int(round(self.guard.qualified_until - time.monotonic())))
            snap['ekf_ttl_s'] = ttl
            snap['pulse_age_ms'] = age
            snap['pulse_timeout_ms'] = int(round(self.guard.pulse_timeout * 1000))
            snap['logs'] = list(self.logs[-30:])
            return snap

    def _ros_cmd(self, cmd, timeout=8.0):
        env_cmd = (
            f'set -e; export ROS_DOMAIN_ID={self.domain_id} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; '
            f'source /opt/ros/lyrical/setup.bash; '
            f'source "$HOME/ardu_ws/install/setup.bash"; '
            f'source "{REPO_ROOT}/install/setup.bash"; '
            f'{cmd}'
        )
        try:
            proc = subprocess.run(
                ['bash', '-lc', env_cmd],
                capture_output=True, text=True, timeout=timeout
            )
            return proc.returncode, (proc.stdout + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            return 124, 'Таймаут команды'
        except Exception as exc:
            return 1, str(exc)

    def _update_windows(self, output):
        # Retained panes remain visible for diagnostics after their process exits.
        live, dead = set(), set()
        for row in output.splitlines():
            name, sep, flag = row.rpartition('|')
            if sep and name:
                (live if flag == '0' else dead).add(name)
        live -= dead
        names = live | dead
        runtime = bool(names & {'runtime', 'controller'})
        required = {'agent', 'camera', 'lidar'}
        required.update({'runtime', 'controller'} if runtime else {'description'})
        with self.lock:
            self.state.update(windows=sorted(live), dead_windows=sorted(dead),
                              missing_windows=sorted(required - names) if names else [],
                              stack_running=required <= live,
                              verified_ekf=runtime and required <= live)

    def _start_tmux_poller(self):
        def poll():
            while True:
                try:
                    proc = subprocess.run(
                        ['tmux', '-L', 'ros67', 'list-panes', '-s', '-t', 'robocar',
                         '-F', '#{window_name}|#{pane_dead}'],
                        capture_output=True, text=True, timeout=3)
                    output = proc.stdout if proc.returncode == 0 else ''
                except (OSError, subprocess.TimeoutExpired):
                    output = ''
                self._update_windows(output)
                time.sleep(.5)
        threading.Thread(target=poll, daemon=True).start()

    def _start_ros_listener(self):
        def listen():
            try:
                import rclpy
                from rclpy.qos import qos_profile_sensor_data
                from sensor_msgs.msg import Image, LaserScan
                from nav_msgs.msg import Odometry
                from std_msgs.msg import String
                try:
                    from ardupilot_msgs.msg import Status
                except ImportError:
                    Status = None
            except ImportError:
                self.log('ROS 2 (rclpy) не найден в этом окружении — телеметрия топиков отключена.')
                return

            rclpy.init()
            node = rclpy.create_node('robocar10_web_panel')
            self.guard.bind(node)
            from rcl_interfaces.srv import GetParameters
            self.params = node.create_client(GetParameters, '/ap/get_parameters')

            def on_cam(_msg):
                self._cam.hit()

            def on_scan(_msg):
                self._scan.hit()

            def on_odom(msg):
                self._odom.hit()
                x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
                vx, vy = msg.twist.twist.linear.x, msg.twist.twist.linear.y
                wz = msg.twist.twist.angular.z
                with self.lock:
                    if self._odom_prev is not None:
                        d = math.hypot(x - self._odom_prev[0], y - self._odom_prev[1])
                        if d < 0.5:
                            self.state['sensors']['distance_m'] = round(
                                self.state['sensors']['distance_m'] + d, 3)
                    self._odom_prev = (x, y)
                    self.state['sensors']['speed_mps'] = round(math.hypot(vx, vy) + abs(wz) * 0.11, 3)

            def on_fault(msg):
                with self.lock:
                    self.state['controller_fault'] = bool(msg.data)
                if msg.data:
                    self.log('Контроллер остановлен: ' + msg.data)

            def on_stage(msg):
                with self.lock:
                    self.state['stage'] = msg.data

            def on_detail(msg):
                self.handle_stop_detail(msg.data)

            def on_diag(msg):
                self.handle_diag(msg.data)

            def on_ap(msg):
                offset = time.monotonic() - (msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9)
                if self.ap_offset is not None and abs(offset-self.ap_offset) > 2:
                    with self.guard.lock:
                        # A pending start must not span two autopilot clock epochs.
                        if self.guard.starting:
                            self.guard.generation += 1
                        self.guard.qualified_until = 0
                        self.signature = None
                self.ap_offset = offset
                if self.restore_pending:
                    self.restore_pending = False
                    threading.Thread(target=self._restore, daemon=True).start()
                with self.lock:
                    self.state['ap'] = {
                        'connected': True, 'received': time.monotonic(),
                        'source_ns': int(msg.header.stamp.sec)*10**9 + int(msg.header.stamp.nanosec),
                        'mode': int(msg.mode),
                        'armed': bool(msg.armed),
                        'flying': bool(msg.flying),
                        'failsafe': list(msg.failsafe),
                    }

            node.create_subscription(Image, '/camera/image_raw', on_cam, 1)
            node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
            node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
            node.create_subscription(String, '/lane_control/fault', on_fault, 10)
            node.create_subscription(String, '/lane_control/stage', on_stage, 10)
            node.create_subscription(String, '/lane_control/stop_detail', on_detail, 10)
            node.create_subscription(String, '/lane_control/diag', on_diag, 10)
            if Status is not None:
                node.create_subscription(Status, '/ap/status', on_ap, qos_profile_sensor_data)

            try:
                while rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=0.1)
            finally:
                node.destroy_node()
                rclpy.try_shutdown()

        threading.Thread(target=listen, daemon=True).start()

    @serialize_demo
    @serialize_setup
    def start_stack(self, verified_ekf=False, race_mode=True, record_bag=False):
        if self.reset_required:
            return dict(ok=False, message='После сброса заново откройте пульт и проверьте датчики')
        snap = self.snapshot()
        if snap['windows'] or snap['dead_windows']:
            return dict(ok=False, message='Сначала остановите текущую сессию')
        if verified_ekf and self.guard.qualified_until <= time.monotonic():
            return dict(ok=False, message='Сначала замерьте 50 см в режиме датчиков')
        with self.lock:
            self.state['start_pitch'] = None
            self.state['race_mode'] = race_mode
            self.state['sensors']['distance_m'] = 0.0
            self.state['stop_detail'] = None
            self.state['record'] = None
            self.state['light'] = None
            self.state['motion'] = None
            self._odom_prev = None
        if self.demo:
            with self.lock:
                self.state['busy'] = False
                self.state['stack_running'] = True
                self.state['verified_ekf'] = verified_ekf
                self.state['windows'] = ['agent', 'lidar', 'camera'] + (
                    ['runtime', 'controller'] if verified_ekf else ['description']
                ) + (['bag'] if record_bag else [])
                self.state['ap'] = {'connected': True, 'mode': 4, 'armed': False, 'flying': False, 'failsafe': []}
                self.state['sensors'].update({'camera_hz': 15.2, 'scan_hz': 10.1,
                                              'odom_hz': 10.0 if verified_ekf else 0.0})
                self.state['stage'] = 'waiting_for_enable'
            self.log(f'ДЕМО: стек запущен (EKF={verified_ekf}, заезд={race_mode}, bag={record_bag}).')
            return {'ok': True, 'message': 'Стек запущен (демо)'}

        flags = []
        if verified_ekf:
            flags.append('--verified-ekf')
        if not race_mode:
            flags.append('--lane-only')
        if record_bag:
            flags.append('--record-bag')
        cmd = f'bash "{TOOLS_DIR}/robocar_start.sh" {" ".join(flags)}'
        self.log(f'Запуск стека: {" ".join(flags) or "только датчики"}...')
        rc, out = self._ros_cmd(cmd, timeout=20.0)
        self.log(out or f'Код выхода {rc}')
        return {'ok': rc == 0, 'message': out or ('Стек запущен' if rc == 0 else f'Ошибка ({rc})')}

    @serialize_demo
    @serialize_setup
    def stop_stack(self):
        if self.demo:
            self._demo_stop.set()
            if self._demo_thread:
                self._demo_thread.join()
            with self.lock:
                self.state['busy'] = False
                self.state['stack_running'] = False
                self.state.update(windows=[], verified_ekf=False, odom_test=None)
                self.state['ap'] = {'connected': False, 'mode': None, 'armed': False, 'flying': False, 'failsafe': []}
                self.state['sensors'].update({'camera_hz': 0.0, 'scan_hz': 0.0, 'odom_hz': 0.0, 'speed_mps': 0.0})
                self.state['stage'] = 'disarmed'
            self.log('ДЕМО: стек остановлен.')
            return {'ok': True, 'message': 'Стек остановлен (демо)'}

        snap = self.snapshot()
        if not (snap['windows'] or snap['dead_windows']):
            return dict(ok=False, message='Нет подтверждённой сессии')
        result = self.guard.stop(sensors_only='description' in snap['windows'] and
                                'controller' not in snap['windows'] and 'runtime' not in snap['windows'])
        if not result['ok']:
            return result
        if 'bag' in snap['windows']:
            # The controller has already stopped. Give rosbag2 time to write its index.
            rc, out = self._ros_cmd("""
                path=$(tmux -L ros67 show-environment -t robocar ROBOCAR_BAG_PATH 2>/dev/null || true)
                tmux -L ros67 send-keys -t robocar:bag C-c
                for i in {1..30}; do
                    dead=$(tmux -L ros67 display-message -p -t robocar:bag '#{pane_dead}' 2>/dev/null || true)
                    if [[ "$dead" != 0 && "$path" == ROBOCAR_BAG_PATH=/* && -s "${path#*=}/metadata.yaml" ]]; then
                        exit 0
                    fi
                    sleep .1
                done
                exit 1
            """, timeout=7.)
            if rc:
                self.log('Не подтверждено закрытие записи rosbag2. ' + out)
        self.log('Остановка стека (tmux)...')
        rc, out = self._ros_cmd('tmux -L ros67 kill-session -t robocar', timeout=18.0)
        self.log(out or f'Код выхода {rc}')
        if rc == 0:
            with self.lock:
                self.state['stack_running'] = False
                self.state['verified_ekf'] = False
                self.state.update(controller_fault=False, windows=[], dead_windows=[], missing_windows=[])
            self.guard.latched = False
        return {'ok': rc == 0, 'message': out or 'Стек остановлен'}

    def force_stop_stack(self, power_removed=False):
        if self.demo:
            return self.stop_stack()
        return self._force_reset(power_removed)

    @serialize_setup
    def _force_reset(self, power_removed):
        if power_removed is not True:
            return dict(ok=False, message='Требуется подтверждение отключения питания моторов')
        with self.guard.lock:
            if (self.guard.owner or self.guard.starting or self.guard.stopping
                    or self.guard.pending or self.reset_required):
                return dict(ok=False, message='Сброс заблокирован. Используйте штатный СТОП')
            if self.snapshot()['ap']['connected']:
                return dict(ok=False, message='Есть связь с Pixhawk. Используйте штатную остановку')
            self.guard.generation += 1
            self.guard.latched = True
            self.guard.qualified_until = 0
            if self.cache:
                self.cache.clear()
            with self.lock:
                self.reset_required = True
        rc, out = self._ros_cmd('tmux -L ros67 kill-session -t robocar', timeout=10.0)
        if rc == 0:
            with self.lock:
                self.state.update(stack_running=False, verified_ekf=False, windows=[])
        message = ('tmux закрыт' if rc == 0 else 'Ошибка сброса tmux: ' + (out or str(rc)))
        message += '. Остановка привода не подтверждена. Оставьте моторы обесточенными.'
        self.log(message)
        return dict(ok=rc == 0, stop_confirmed=False, message=message)

    def readiness(self, snap, owner):
        checks = []
        def check(name, ok):
            checks.append(dict(name=name, ok=bool(ok)))

        # Для невыполненной проверки в названии сразу видно, что именно не так.
        gone = list(snap.get('dead_windows') or []) + list(snap.get('missing_windows') or [])
        check('Обязательные процессы работают' + (': нет ' + ', '.join(gone) if gone else ''),
              snap['stack_running'])
        for title, key in (('Камера', 'camera_hz'), ('Лидар', 'scan_hz')):
            rate = snap['sensors'][key]
            check(f'{title} ≥ 5 Гц' + ('' if rate >= 5 else f': сейчас {rate} Гц'), rate >= 5)
        check('Связь с Pixhawk' + ('' if snap['ap']['connected'] else ': статус не приходит'),
              snap['ap']['connected'])
        check('Режим управления с EKF' + ('' if snap['verified_ekf'] else
              ': система запущена только с датчиками или не запущена'), snap['verified_ekf'])
        if self.reset_required:
            check('Требуется новая сессия пульта', False)
        if snap['verified_ekf']:
            rate = snap['sensors']['odom_hz']
            check('Одометрия ≥ 5 Гц' + ('' if rate >= 5 else f': сейчас {rate} Гц'), rate >= 5)
            if self.demo:
                check('Замер 50 см действителен', time.monotonic() < self.guard.qualified_until)
                check('Нет активного заезда', not snap['busy'])
            else:
                for reason in self.guard.blockers(owner, snap):
                    check(reason, False)
        return dict(ok=all(item['ok'] for item in checks), checks=checks)

    def check_ready(self, owner=None):
        result = self.readiness(self.snapshot(), owner)
        self.log('Предварительная проверка: ' + ('пройдена' if result['ok'] else 'есть замечания'))
        return result

    def status(self, owner):
        snap = self.snapshot()
        snap['readiness'] = self.readiness(snap, owner)
        return snap

    @serialize_demo
    def start_race(self, owner=None):
        if self.reset_required:
            return dict(ok=False, message='После сброса требуется новая сессия пульта')
        snap = self.snapshot()
        if not snap['stack_running'] or not snap['verified_ekf']:
            msg = 'Сначала выберите «Управление с EKF» и запустите систему.'
            self.log('Отказ старта: ' + msg)
            return {'ok': False, 'message': msg}

        if self.demo:
            if not self.readiness(snap, owner)['ok']:
                return dict(ok=False, message='Заезд уже выполняется или требуется новый замер')
            with self.lock:
                self.state['busy'] = True
            self._demo_stop.clear()
            self.log('ДЕМО: запуск сценария')

            def run_demo():
                steps = [
                    ('wait_green', 0.0, 0.0, 2.0, 'Светофор: красный → жёлтый → зелёный...'),
                    ('sprint', 0.06, 2.55, 2.5, 'Зелёный! Стартовый разгон...'),
                    ('brake_hold', 0.0, 2.72, 1.5, 'Торможение в зоне, выдержка 1,5 с...'),
                    ('lane_to_construction', 0.06, 7.80, 2.0, 'Движение по полосе к стройке...'),
                    ('construction_bypass', 0.06, 9.40, 2.0, 'Объезд блоков на стройке...'),
                    ('parking_hold', 0.0, 11.20, 1.8, 'Парковка, выдержка 2,5 с...'),
                    ('GATE_WAIT', 0.0, 13.50, 1.8, 'Остановка перед шлагбаумом...'),
                    ('FINISH_CROSS', 0.06, 15.80, 1.8, 'Шлагбаум открыт → финиш!'),
                    ('FINISHED', 0.0, 16.30, 0.2, 'Трасса пройдена!'),
                ]
                if not snap['race_mode']:
                    steps = [
                        ('lane_only', .12, .0, 5., 'Только полоса: движение без светофора'),
                        ('FINISHED', 0., .60, .2, 'Участок пройден'),
                    ]
                with self.lock:
                    self.state['ap'].update({'mode': 15, 'armed': True, 'flying': True})
                for stage, spd, dist, dur, text in steps:
                    if self._demo_stop.is_set():
                        return
                    with self.lock:
                        self.state['stage'] = stage
                        self.state['sensors']['speed_mps'] = spd
                        self.state['sensors']['distance_m'] = dist
                        self.state['ap']['mode'] = 4 if spd == 0.0 else 15
                    self.log('ДЕМО: ' + text)
                    if self._demo_stop.wait(dur):
                        return
                with self.lock:
                    self.state['ap'].update({'mode': 4, 'armed': False, 'flying': False})

            def worker():
                try:
                    run_demo()
                finally:
                    with self.lock:
                        self.state['busy'] = False

            self._demo_thread = threading.Thread(target=worker, daemon=True)
            self._demo_thread.start()
            return {'ok': True, 'message': 'Заезд запущен (демо)'}

        if self.cache and self.guard.qualified_until > time.monotonic():
            generation = self.guard.generation
            try:
                if self.signature != self._signature():
                    self.guard.qualified_until = 0
                    self.cache.clear()
                    return dict(ok=False, message='Изменились параметры одометрии. Повторите замер')
            except Exception as exc:
                return dict(ok=False, message='Не удалось сверить параметры: %s' % exc)
            if generation != self.guard.generation:
                return dict(ok=False, message='Старт отменён')
        result = self.guard.start(owner)
        self.log(result['message'])
        return result

    @serialize_demo
    def emergency_stop(self):
        self.log('!!! АВАРИЙНЫЙ СТОП !!!')
        if self.demo:
            self._demo_stop.set()
            if self._demo_thread:
                self._demo_thread.join()
            with self.lock:
                self.state['busy'] = False
                self.state['stage'] = 'operator'
                self.state['sensors']['speed_mps'] = 0.0
                self.state['ap'].update({'mode': 4, 'armed': False, 'flying': False})
            return {'ok': True, 'message': 'Остановлен (демо)'}

        return self.guard.stop()

    @serialize_demo
    @serialize_setup
    def run_odom_check(self):
        if not self.odom_lock.acquire(blocking=False):
            return dict(ok=False, reason='Замер уже выполняется')
        try:
            return self._measure()
        finally:
            self.odom_lock.release()

    def _signature(self):
        return fingerprint(REPO_ROOT, self.domain_id, read_settings(self.params))

    def _restore(self):
        if not self.odom_lock.acquire(blocking=False):
            return
        try:
            generation = self.guard.generation
            sig = self._signature()
            now = time.monotonic()
            until, result = self.cache.load(sig, now, now-self.ap_offset)
            with self.guard.lock:
                if (until and generation == self.guard.generation and not self.reset_required
                        and not self.guard.unexpected_arm
                        and self.snapshot()['ap']['connected']):
                    self.signature = sig
                    self.guard.qualified_until = until
                    with self.lock:
                        self.state['odom_test'] = result
                    self.log('Замер восстановлен, осталось %d с' % (until-now))
                elif not until:
                    self.cache.clear()
        except Exception as exc:
            self.log('Допуск не восстановлен: %s' % exc)
        finally:
            self.odom_lock.release()

    def _measure(self):
        snap = self.snapshot()
        if (not snap['stack_running'] or snap['verified_ekf'] or self.guard.owner
                or 'description' not in snap['windows']
                or {'runtime', 'controller'}.intersection(snap['windows'])):
            return dict(ok=False, reason='Требуется режим только датчиков')
        if self.demo:
            self.guard.qualified_until = time.monotonic() + 3600
            res = {'ok': True, 'target_m': 0.50, 'displacement_m': 0.497, 'forward_m': 0.496,
                   'error_pct': -0.6, 'max_step_m': 0.012, 'samples': 95}
            with self.lock:
                self.state['odom_test'] = res
            self.log('ДЕМО: тест одометрии 50 см пройден (0.497 м, ошибка -0.6%).')
            return res

        self.guard.qualified_until = 0
        self.signature = None
        if self.cache:
            try:
                self.cache.clear()
            except OSError as exc:
                return dict(ok=False, reason=str(exc))
        ap = snap['ap']
        if (not ap['connected'] or ap['mode'] != 4 or ap['armed'] is not False
                or ap['flying'] is not False or ap['failsafe']):
            return dict(ok=False, reason='Для замера дождитесь связи с Pixhawk, Hold и Disarmed без аварий.')
        generation = self.guard.generation
        self.log('Запущен тест одометрии 50 см (12 с): плавно прокатите робота вперёд на 0,50 м...')
        rc, out = self._ros_cmd(
            f'python3 "{TOOLS_DIR}/robocar_odom_check.py" --target 0.50 --duration 12', timeout=22.0)
        try:
            start = out.find('{')
            res = json.JSONDecoder().raw_decode(out[start:])[0] if start >= 0 else {'ok': False, 'raw': out}
        except Exception:
            res = {'ok': False, 'raw': out}
        if rc == 0 and res.get('ok') is True and generation == self.guard.generation:
            measured = time.monotonic()
            try:
                sig = self._signature()
                with self.guard.lock:
                    if generation != self.guard.generation or not self.snapshot()['ap']['connected']:
                        raise ValueError('замер прерван')
                    self.cache.save(res, sig, measured, measured-self.ap_offset)
                    self.signature = sig
                    self.guard.qualified_until = measured + TTL
            except Exception as exc:
                res = dict(ok=False, reason='Не удалось подтвердить настройки: %s' % exc)
        else:
            res['ok'] = False
        if res.get('reason') == 'no_ap_status':
            res.update(code='no_ap_status',
                       reason='Не получен статус Pixhawk. Запустите только датчики, дождитесь Hold и Disarmed и повторите замер.')
        with self.lock:
            self.state['odom_test'] = res
        self.log('Тест одометрии завершён: ' + ('OK' if res.get('ok') else f'ОШИБКА ({res})'))
        return res


HTML_PAGE = """<!doctype html>
<html lang="ru">
<head><link rel="icon" href="data:,">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Robocar №10 — Пульт запуска</title>
<style>
  :root{--bg:#0f172a;--card:#1e293b;--border:#334155;--ink:#f8fafc;--muted:#94a3b8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--accent:#3b82f6}
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink);padding:18px}
  .wrap{max-width:920px;margin:0 auto;display:grid;gap:16px}
  header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}
  h1{margin:0;font-size:24px}
  .badge{padding:5px 12px;border-radius:999px;font-size:13px;font-weight:700;background:#1e293b;border:1px solid var(--border)}
  .badge.demo{background:#422006;border-color:#f59e0b;color:#fde68a}
  .badge.live{background:#052e16;border-color:#22c55e;color:#bbf7d0}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
  .card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px}
  .label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px}
  .val{font-size:20px;font-weight:700}
  .sub{font-size:13px;color:var(--muted);margin-top:4px}
  .ok{color:var(--ok)}.warn{color:var(--warn)}.err{color:var(--err)}
  .stage-box{text-align:center;padding:18px;border-radius:14px;background:#0b1324;border:1px solid var(--border)}
  .stage-title{font-size:26px;font-weight:800;margin-top:4px}
  .controls{display:grid;gap:12px}
  .opts{display:flex;flex-wrap:wrap;gap:16px;align-items:center;font-size:14px}
  .opts label{display:flex;align-items:center;gap:7px;cursor:pointer}
  .row{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
  button{border:0;border-radius:12px;padding:14px 16px;font-size:16px;font-weight:700;cursor:pointer;transition:.15s;color:#fff}
  button:disabled{opacity:.45;cursor:not-allowed}
  .btn-blue{background:var(--accent)}.btn-blue:hover{background:#2563eb}
  .btn-slate{background:#475569}.btn-slate:hover{background:#334155}
  .btn-start{background:linear-gradient(135deg,#16a34a,#22c55e);font-size:22px;padding:20px;box-shadow:0 8px 24px #16a34a44}
  .btn-start:hover{filter:brightness(1.08)}
  .btn-stop{background:linear-gradient(135deg,#dc2626,#ef4444);font-size:22px;padding:20px;box-shadow:0 8px 24px #dc262655}
  .btn-stop:hover{filter:brightness(1.08)}
  .checklist{display:grid;gap:6px;margin-top:10px;font-size:14px}
  .log{background:#020617;border:1px solid var(--border);border-radius:10px;padding:12px;height:180px;overflow:auto;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:#cbd5e1;white-space:pre-wrap}
  .hint{font-size:13px;color:var(--muted);line-height:1.5}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Robocar №10 · Пульт запуска</h1>
      <div class="hint">Скрытие вкладки прерывает управление. При потере связи используйте аппаратную Safety. Стоп с клавиатуры — <b>Пробел</b> или <b>Esc</b>.</div>
    </div>
    <span id="modeBadge" class="badge">Подключение...</span>
  </header>

  <div class="stage-box">
    <div class="label">Текущая стадия</div>
    <div id="stageText" class="stage-title">—</div>
    <div id="stageRaw" class="sub"></div>
    <div id="causeText" class="sub" role="status" style="margin-top:6px;color:#fde68a;font-weight:600"></div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">Стек на Orange Pi</div>
      <div id="stackVal" class="val">—</div>
      <div id="stackSub" class="sub"></div>
    </div>
    <div class="card">
      <div class="label">Pixhawk / Привод</div>
      <div id="apVal" class="val">—</div>
      <div id="apSub" class="sub"></div>
    </div>
    <div class="card">
      <div class="label">Камера и Лидар</div>
      <div id="sensVal" class="val">—</div>
      <div id="sensSub" class="sub"></div>
      <div id="pitchVal" class="sub" aria-live="polite"></div>
    </div>
    <div class="card">
      <div class="label">Одометрия</div>
      <div id="odomVal" class="val">—</div>
      <div id="odomSub" class="sub"></div>
    </div>
  </div>

  <div class="card controls">
    <div class="label">Управление заездом</div>
    <div class="opts">
      <label><input type="radio" name="runMode" value="race" checked> Заезд без парковки (со светофором)</label>
      <label><input type="radio" name="runMode" value="lane"> Только полоса (ПР13)</label>
      <label><input type="checkbox" id="chkEkf" disabled> Управление с EKF (runtime)</label>
      <label><input type="checkbox" id="chkBag" disabled> Записывать заезд: лидар, команды, кадры камеры</label>
    </div>

    <div class="hint" id="configHint">Получаю состояние системы…</div>
    <div class="row">
      <button class="btn-blue" id="btnStack" disabled onclick="startStack()">1. Запустить систему</button>
      <button class="btn-slate" onclick="checkReady()">2. Проверить готовность</button>
      <button class="btn-slate" id="btnStopStack" onclick="stopStack()">Остановить систему</button>
      <button class="btn-slate" id="btnResetStack" onclick="forceStopStack()" title="Использовать только если физически отключено питание моторов">Сброс tmux (питание снято)</button>
    </div>

    <div id="checkBox" class="checklist"></div>

    <div class="row">
      <button id="btnStart" disabled class="btn-start" onclick="startRace()">▶ 3. СТАРТ ЗАЕЗДА</button>
      <button class="btn-stop" onclick="emergencyStop()">■ СТОП (Hold + Disarm)</button>
    </div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
      <div>
        <div class="label" style="margin:0">Проверка одометрии · 50 см</div>
        <div class="hint" id="odomHint">Получаю состояние одометрии…</div>
      </div>
      <button class="btn-slate" id="btnOdom" disabled onclick="runOdomCheck()">Замерить 50 см</button>
    </div>
    <div id="odomResult" role="status" class="sub" style="margin-top:8px"></div>
  </div>

  <div class="card">
    <div class="label">Журнал событий</div>
    <div id="logBox" class="log"></div>
  </div>
</div>

<script>
const client = crypto.randomUUID();
async function post(url, body={}) {
  body.client = client;
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json','X-Panel':'__TOKEN__'}, body:JSON.stringify(body)});
  return await r.json();
}
let refreshId = 0;
let showChecks = false;
let startingStack = false;
let stoppingStack = false;
function lockSetup() {
  for (const name of ['btnOdom','btnStack','btnStopStack','btnResetStack','btnStart'])
    document.getElementById(name).disabled = true;
}
function clearChecks() {
  refreshId++;
  showChecks = false;
  document.getElementById('checkBox').replaceChildren();
}
async function startStack() {
  const button = document.getElementById('btnStack');
  if (button.disabled) return;
  button.disabled = true;
  startingStack = true;
  lockSetup();
  clearChecks();
  const race_mode = document.querySelector('input[name="runMode"]:checked').value === 'race';
  const verified_ekf = document.getElementById('chkEkf').checked;
  const record_bag = document.getElementById('chkBag').checked;
  try {
    const res = await post('/api/stack/start', {verified_ekf, race_mode, record_bag});
    if (!res.ok) alert(res.message);
  } finally {
    startingStack = false;
    await refresh();
  }
}
async function stopStack(force=false) {
  if (measuring || startingStack || stoppingStack) return;
  stoppingStack = true;
  lockSetup();
  clearChecks();
  try {
    const result = force ? await post('/api/stack/force_stop', {power_removed:true})
                         : await post('/api/stack/stop');
    if (force || !result.ok) alert(result.message);
  } finally {
    stoppingStack = false;
    await refresh();
  }
}
async function forceStopStack() {
  if (!confirm('Подтвердите, что питание моторов физически отключено. Принудительно закрыть tmux-сессию?')) return;
  await stopStack(true);
}
async function checkReady() {
  clearChecks();
  showChecks = true;
  await refresh();
}
function renderChecks(s) {
  const box = document.getElementById('checkBox');
  box.replaceChildren();
  if (!showChecks) return;
  for (const item of s.readiness.checks) {
    const row = document.createElement('div');
    row.className = item.ok ? 'ok' : 'err';
    row.textContent = (item.ok ? '✓ ' : '✗ ') + item.name;
    box.appendChild(row);
  }
}
async function startRace() {
  clearChecks();
  const btn = document.getElementById('btnStart');
  btn.disabled = true;
  try {
    const res = await post('/api/start_race');
    if (!res.ok) alert(res.message);
  } catch(e) { alert("Связь потеряна. Примените Safety!"); } finally {
    btn.disabled = true;
    refresh();
  }
}
async function emergencyStop() {
  clearChecks();
  document.getElementById('stageText').textContent='Остановка запрошена';
  try {
    const result = await post('/api/stop');
    if (!result.ok) alert(result.message);
  } catch(e) { alert('Нет подтверждения остановки. Примените Safety!'); }
  refresh();
}
let measuring = false;
let measureNotice = '';

function renderSetup(s) {
  const locked = Boolean(s.windows.length || s.dead_windows.length);
  const changing = Boolean(startingStack || stoppingStack || measuring || s.setup_action);
  document.getElementById('btnStopStack').disabled = changing || !locked;
  document.getElementById('btnResetStack').disabled = changing || !locked;
  const runtime = s.windows.includes('runtime');
  const valid = s.ekf_ttl_s > 0;
  const ekf = document.getElementById('chkEkf');
  const bag = document.getElementById('chkBag');
  ekf.disabled = startingStack || locked || !valid;
  bag.disabled = startingStack || locked;
  document.getElementById('btnStack').disabled = changing || locked;
  if (locked) {
    ekf.checked = runtime;
    bag.checked = s.windows.includes('bag');
  } else if (!valid) {
    ekf.checked = false;
  }
  for (const option of document.querySelectorAll('input[name="runMode"]')) {
    option.disabled = startingStack || locked;
    if (locked) option.checked = option.value === (s.race_mode ? 'race' : 'lane');
  }
  const config = document.getElementById('configHint');
  if (startingStack) {
    config.textContent = 'Запуск системы…';
  } else if (locked && !s.stack_running) {
    config.textContent = 'Система запущена частично. Проверь список процессов на Orange Pi.';
  } else if (locked) {
    config.textContent = 'Показаны активные настройки. Изменить их можно после остановки системы.';
  } else {
    config.textContent = valid ? 'Для заезда выбери управление с EKF и запусти систему.'
                               : 'Сначала запусти только датчики для замера 50 см.';
  }

  const ap = s.ap;
  const safe = ap.connected && ap.mode === 4 && ap.armed === false &&
               ap.flying === false && !ap.failsafe.length;
  const sensorsOnly = s.stack_running && s.windows.includes('description') &&
                      !runtime && !s.windows.includes('controller') && !s.verified_ekf;
  const btn = document.getElementById('btnOdom');
  btn.disabled = changing || s.busy || !sensorsOnly || !safe;
  const hint = document.getElementById('odomHint');
  if (stoppingStack || s.setup_action === 'stop_stack' || s.setup_action === '_force_reset') {
    hint.textContent = 'Система останавливается. Для замера запусти только датчики.';
    return;
  }
  if (measuring || s.setup_action === 'run_odom_check') {
    hint.textContent = 'Плавно прокати робота вперёд на 50 см за 12 с.';
    return;
  }
  if (s.verified_ekf && valid) {
    hint.textContent = 'Управление с EKF загружено. Повторный замер не требуется.';
  } else if (s.verified_ekf) {
    hint.textContent = 'Новый замер доступен только в режиме датчиков после остановки системы.';
  } else if (!sensorsOnly) {
    hint.textContent = valid ? 'Результат замера сохранён.' : 'Замер доступен только в режиме датчиков.';
  } else if (!safe) {
    hint.textContent = 'Для замера нужна связь с Pixhawk, Hold и Disarmed без аварий.';
  } else if (valid) {
    hint.textContent = 'Для перехода к управлению останови систему и выбери EKF. Новый замер заменит текущий.';
  } else {
    hint.textContent = 'При Hold и Disarmed нажми «Замерить 50 см» и плавно прокати робота вперёд на 50 см за 12 с.';
  }

  const el = document.getElementById('odomResult');
  const r = s.odom_test;
  const measured = Number.isFinite(r?.displacement_m)
    ? ' · ' + (r.displacement_m * 100).toFixed(1).replace('.', ',') + ' см' : '';
  el.className = 'sub';
  if (valid) {
    el.classList.add('ok');
    el.textContent = 'Замер пройден' + (r?.ok ? measured : '') + '. Допуск действует.';
  } else if (r?.ok === false) {
    el.classList.add('err');
    el.textContent = 'Замер не пройден' + measured + '. ' + (r.reason || 'Проверь траекторию и данные одометрии.');
  } else {
    el.textContent = measureNotice || (r?.ok ? 'Допуск истёк или сброшен. Нужен новый замер.' : '');
  }
}
async function runOdomCheck() {
  const button = document.getElementById('btnOdom');
  if (button.disabled || measuring || stoppingStack || startingStack) return;
  measuring = true;
  lockSetup();
  button.disabled = true;
  measureNotice = '';
  clearChecks();
  const el = document.getElementById('odomResult');
  el.className = 'sub';
  let left = 12;
  el.textContent = 'Замер 50 см · 12 с';
  const timer = setInterval(() => {
    left -= 1;
    el.textContent = left > 0 ? 'Замер 50 см · ' + left + ' с' : 'Ожидаю результат замера…';
  }, 1000);
  try {
    const res = await post('/api/odom_check');
    if (!res.ok) measureNotice = res.reason || 'Не удалось получить результат замера.';
  } catch (error) {
    measureNotice = 'Нет ответа от пульта. Проверь связь перед повторным замером.';
  } finally {
    clearInterval(timer);
    measuring = false;
    await refresh();
  }
}
async function refresh() {
  const id = ++refreshId;
  try {
    const response = await fetch('/api/status', {cache:'no-store', headers:{'X-Client':client},
      signal: AbortSignal.timeout(2000)});
    const s = await response.json();
    if (id !== refreshId) return;
    renderChecks(s);
    document.getElementById('btnStart').disabled = !s.readiness.ok || measuring || startingStack || stoppingStack || Boolean(s.setup_action);
    renderSetup(s);
    const badge = document.getElementById('modeBadge');
    const pulseTxt = s.pulse_age_ms !== null ? ` · пульс ${s.pulse_age_ms} мс` : '';
    badge.textContent = (s.demo ? 'ДЕМО БЕЗ РОБОТА' : 'РОБОТ №10 · LIVE') + pulseTxt;
    badge.className = 'badge ' + (s.demo ? 'demo' : 'live');

    document.getElementById('stageText').textContent = s.stage_ru;
    document.getElementById('stageRaw').textContent = s.stage;
    document.getElementById('causeText').textContent = s.cause_ru ? 'Первичная причина: ' + s.cause_ru : (s.hint_ru || '');

    document.getElementById('stackVal').innerHTML = s.stack_running
      ? '<span class="ok">Запущен</span>' : '<span class="warn">Остановлен</span>';
    const notes = [];
    if (s.windows.length) notes.push(s.windows.join(', '));
    if (s.dead_windows.length) notes.push('Завершились: ' + s.dead_windows.join(', '));
    if (s.missing_windows.length) notes.push('Нет процессов: ' + s.missing_windows.join(', '));
    document.getElementById('stackSub').textContent = notes.join(' · ') || 'Нет активной сессии';
    if (!s.stack_running && notes.length)
      document.getElementById('stackVal').textContent = 'Запущен частично';

    const ap = s.ap;
    document.getElementById('apVal').innerHTML = ap.connected
      ? `${ap.mode_ru} · ${ap.armed ? '<span class="warn">ARMED</span>' : '<span class="ok">Disarmed</span>'}`
      : '<span class="err">Нет связи</span>';
    document.getElementById('apSub').textContent = ap.connected
      ? `flying: ${ap.flying}` : 'Запусти стек / проверь UART3';

    document.getElementById('sensVal').textContent = `${s.sensors.camera_hz} / ${s.sensors.scan_hz} Гц`;
    const rec = s.record && s.record.frames !== null && s.record.frames !== undefined
      ? ` · записано кадров ${s.record.frames}` + (s.record.dropped ? `, пропущено ${s.record.dropped}` : '') : '';
    const sens = document.getElementById('sensSub');
    sens.classList.toggle('err', Boolean(s.record && s.record.error));
    sens.textContent = s.record && s.record.error ? 'Ошибка записи камеры · ' + s.record.error :
      'Камера / Лидар C1' + (s.record && s.record.enabled === false ? ' · запись кадров выключена' : rec);

    const pv = document.getElementById('pitchVal'), p = s.start_pitch;
    const issues = {motion:'Оставьте робота неподвижным', lines:'Поставьте по центру между жёлтой и белой линиями',
      unstable:'Разметка нестабильна', range:'Наклон вне диапазона. Проверьте крепление камеры',
      stale:'Нет свежей оценки', waiting:'Определяю наклон по разметке'};
    pv.classList.toggle('err', !!p && !p.ready);
    pv.textContent = s.fixed_horizon_px ? 'Фиксированный горизонт · ' + s.fixed_horizon_px + ' px' : !p ? '' : p.ready ?
      'Наклон ' + (p.delta_deg > 0 ? '+' : '') + Number(p.delta_deg).toFixed(2).replace('.', ',') +
      '° · горизонт ' + Number(p.row).toFixed(1).replace('.', ',') + ' px · ' + (p.locked ? 'зафиксирован' : 'готов') :
      'Камера · ' + (issues[p.reason] || issues.waiting);
    document.getElementById('odomVal').textContent = `${s.sensors.distance_m.toFixed(2)} м`;
    const ttlTxt = s.ekf_ttl_s > 0 ? ` · допуск EKF ${Math.floor(s.ekf_ttl_s / 60)}м ${s.ekf_ttl_s % 60}с` : '';
    document.getElementById('odomSub').textContent = `${s.sensors.odom_hz} Гц · ${s.sensors.speed_mps.toFixed(2)} м/с${ttlTxt}`;

    const logBox = document.getElementById('logBox');
    logBox.textContent = s.logs.join('\\n');
    logBox.scrollTop = logBox.scrollHeight;
  } catch (e) {
    if (id !== refreshId) return;
    clearChecks();
    for (const key of ['btnStart','btnStack','btnOdom','chkEkf','chkBag'])
      document.getElementById(key).disabled = true;
    for (const option of document.querySelectorAll('input[name="runMode"]')) option.disabled = true;
    document.getElementById('odomResult').textContent = '';
    document.getElementById('odomHint').textContent = 'Состояние одометрии неизвестно.';
    document.getElementById('configHint').textContent = 'Показаны последние настройки. Нет связи с роботом.';
    document.getElementById('modeBadge').textContent='Связь потеряна. Примените Safety!';
    for (const key of ['stackVal','stackSub','apVal','apSub','stageText','stageRaw','sensVal','sensSub','pitchVal','odomVal','odomSub'])
      document.getElementById(key).textContent = 'Нет данных';
  }
}
window.addEventListener('keydown', e => {
  if (e.repeat) return;
  if (e.code === 'Space' || e.code === 'Escape') {
    e.preventDefault();
    emergencyStop();
  }
});
async function pollStatus() {
  await refresh();
  setTimeout(pollStatus, 700);
}
pollStatus();
let pending = false;
setInterval(async () => {
  if (pending || document.hidden) return;
  pending = true;
  try { await post('/api/pulse'); } catch(e) {} finally { pending = false; }
}, 150);
</script>
</body>
</html>
"""


def make_handler(ctrl: RobotController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, data, code=200):
            raw = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.headers.get('Host') not in ('127.0.0.1:%s' % self.server.server_port,
                                                'localhost:%s' % self.server.server_port):
                self.send_error(403)
                return
            if self.path in ('/', '/index.html'):
                raw = HTML_PAGE.replace('__TOKEN__',ctrl.token).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Frame-Options', 'DENY')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == '/api/status':
                self._send_json(ctrl.status(self.headers.get("X-Client")))
            else:
                self.send_error(404)

        def do_POST(self):
            if (self.headers.get('X-Panel') != ctrl.token or
                    self.headers.get('Host') not in ('127.0.0.1:%s' % self.server.server_port,
                                                     'localhost:%s' % self.server.server_port)):
                self.send_error(403)
                return
            length = int(self.headers.get('Content-Length', '0') or 0)
            body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            owner = body.get('client')
            if self.path == '/api/pulse':
                self._send_json(dict(ok=bool(owner) and ctrl.guard.heartbeat(owner)))
            elif self.path == '/api/stack/start':
                res = ctrl.start_stack(
                    verified_ekf=body.get('verified_ekf') is True,
                    race_mode=bool(body.get('race_mode', True)),
                    record_bag=bool(body.get('record_bag', False)),
                )
                self._send_json(res)
            elif self.path == '/api/stack/stop':
                self._send_json(ctrl.stop_stack())
            elif self.path == '/api/stack/force_stop':
                self._send_json(ctrl.force_stop_stack(body.get('power_removed')))
            elif self.path == '/api/check':
                self._send_json(ctrl.check_ready(owner))
            elif self.path == '/api/start_race':
                self._send_json(ctrl.start_race(owner))
            elif self.path == '/api/stop':
                self._send_json(ctrl.emergency_stop())
            elif self.path == '/api/odom_check':
                self._send_json(ctrl.run_odom_check())
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--domain-id', type=int, default=23)
    parser.add_argument('--pulse-timeout', type=float, default=1.5, help='Operator Wi-Fi heartbeat timeout in seconds')
    parser.add_argument('--demo', action='store_true', help='Run offline demo mode without robot/ROS 2')
    parser.add_argument('--open', dest='open_browser', action='store_true', help='Open UI in default browser')
    args = parser.parse_args()

    if args.host != '127.0.0.1':
        parser.error('Только 127.0.0.1 через SSH')
    os.environ.update(ROS_DOMAIN_ID=str(args.domain_id), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    ctrl = RobotController(demo=args.demo, domain_id=args.domain_id, pulse_timeout=args.pulse_timeout)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    url = f'http://{args.host}:{args.port}'
    print(f'Robocar 10 Panel listening on {url} (demo={args.demo})', flush=True)
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    def shutdown(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, shutdown)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if ctrl.guard.owner or ctrl.guard.starting:
            ctrl.emergency_stop()
        server.server_close()


if __name__ == '__main__':
    raise SystemExit(main())
