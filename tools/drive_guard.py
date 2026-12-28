"""One active operator, typed ROS service calls, positive stop confirmation."""
import threading
import time


class DriveGuard:
    def __init__(self, snapshot, log, pulse_timeout=0.65):
        self.snapshot = snapshot
        self.log = log
        self.pulse_timeout = float(pulse_timeout)
        self.lock = threading.RLock()
        self.stop_lock = threading.Lock()
        self.clients = {}
        self.owner = None
        self.unexpected_arm = False
        self.last_emergency = float('-inf')
        self.pulse = 0.
        self.generation = 0
        self.stopping = False
        self.pending = set()
        self.publisher = None
        self.latched = False
        self.starting = False
        self.qualified_until = 0.

    @staticmethod
    def explain(code):
        """Русское пояснение к коду причины из lane_control или robocar_runtime."""
        try:
            from autorace_67.reasons import REASON_RU
            return f'{REASON_RU[code]} ({code})' if code in REASON_RU else code
        except ImportError:
            return code

    def bind(self, node):
        from ardupilot_msgs.srv import ModeSwitch, ArmMotors
        from std_srvs.srv import SetBool, Trigger
        from std_msgs.msg import Bool

        for name, service, field in [
            ('/ap/mode_switch', ModeSwitch, 'status'),
            ('/ap/arm_motors', ArmMotors, 'result'),
            ('/ap/prearm_check', Trigger, 'success'),
            ('/robocar/check_ready', Trigger, 'success'),
            ('/lane_control/check_inputs', Trigger, 'success'),
            ('/lane_control/enable', SetBool, 'success'),
            ('/robocar/enable_control', SetBool, 'success'),
        ]:
            self.clients[name] = (node.create_client(service, name), service, field)
        pub = node.create_publisher(Bool, '/robocar/operator_present', 1)
        self.publisher = lambda value: pub.publish(Bool(data=value))
        threading.Thread(target=self.watch, daemon=True).start()

    def heartbeat(self, owner):
        with self.lock:
            if self.owner and self.owner != owner:
                return False
            if self.owner and time.monotonic() - self.pulse > self.pulse_timeout:
                return False
            self.last_client = owner
            self.pulse = time.monotonic()
            return True

    def pulse_age_ms(self):
        with self.lock:
            if self.pulse <= 0:
                return None
            return round((time.monotonic() - self.pulse) * 1000.0)

    def watch(self):
        while True:
            time.sleep(.08)
            self.watch_once()

    def watch_once(self):
        lost = None
        with self.lock:
            if self.stopping:
                return
            idle = not self.owner
            try:
                snap = self.snapshot()
                ap = snap['ap']
                if idle:
                    if not ap['connected'] or not (ap['armed'] or ap['flying']):
                        return
                    self.unexpected_arm = self.latched = True
                    self.qualified_until = 0.
                    now = time.monotonic()
                    if now - self.last_emergency < 1.5:
                        return
                    self.last_emergency = now
                    self.log('АВАРИЯ: Armed без оператора. Запрошены Hold и Disarm. Отключите тягу.')
                elif self.live(snap) and (self.starting or (ap['armed'] and ap['flying']
                                                            and ap['mode'] in (4, 15))):
                    self.publisher(True)
                    return
                else:
                    lost = (self.pulse_age_ms(), snap, dict(ap))
            except Exception as exc:
                self.log(str(exc))
                if idle:
                    return
        self.stop(sensors_only=idle and not snap.get('verified_ekf'))

        if lost is not None:
            age, state, ap = lost
            reasons = []
            if age is None or age >= round(1000 * self.pulse_timeout):
                reasons.append(f'нет пульса вкладки ({age} мс)')
            if state.get('controller_fault'):
                detail = state.get('stop_detail') or {}
                if detail.get('reason') == 'finished':
                    reasons.append('штатная остановка на финише')
                else:
                    reasons.append('ошибка контроллера' + (': ' + str(detail['text']) if detail.get('text') else ''))
            if not ap.get('connected') or ap.get('failsafe'):
                reasons.append('связь или защита Pixhawk')
            if not state.get('fresh') or not state.get('stack_running') or not state.get('verified_ekf'):
                reasons.append('данные устарели или стек не готов')
            if not reasons:
                reasons.append(f"Pixhawk mode={ap.get('mode')} armed={ap.get('armed')} flying={ap.get('flying')}")
            self.log('Причина остановки — ' + ', '.join(reasons))

    def live(self, s=None):
        if s is None:
            s = self.snapshot()
        return (not s.get('controller_fault', False)
                and time.monotonic() - self.pulse <= self.pulse_timeout and s['ap']['connected']
                and not s['ap']['failsafe'] and s['stack_running']
                and s['verified_ekf'] and s['fresh'])

    def blockers(self, owner, s):
        """Причины, по которым старт сейчас запрещён. Условия прежние, текст подробнее."""
        with self.lock:
            ap = s['ap']
            reasons = []
            if self.owner or self.pending or self.starting or self.stopping:
                what = ('идёт остановка' if self.stopping else 'идёт пуск' if self.starting
                        else 'заезд уже идёт' if self.owner else 'прошлая команда ещё не подтверждена')
                reasons.append('Есть активное управление или незавершённая команда: ' + what)
            if self.unexpected_arm:
                reasons.append('Неожиданный Armed. Отключите тягу и проверьте источник команд')
            if self.latched or s.get('controller_fault'):
                last = (s.get('stop_detail') or {}).get('text')
                reasons.append('После остановки или ошибки перезапустите систему'
                               + (f'. Последняя остановка: {last}' if last else ''))
            if time.monotonic() >= self.qualified_until:
                reasons.append('Нужен новый замер 50 см: допуск одометрии истёк или сброшен')
            if s.get('start_pitch') is not None and s['start_pitch'].get('ready') is not True:
                reasons.append('Наклон камеры пока не подтверждён по стартовой разметке')
            if not owner or getattr(self, 'last_client', None) != owner or not self.live(s):
                reasons.extend(self.link_reasons(owner, s))
            if ap['armed'] or ap['mode'] != 4 or ap['flying']:
                now = ', '.join(text for flag, text in ((ap['armed'], 'Armed'), (ap['flying'], 'тяга разрешена'),
                                                        (ap['mode'] != 4, f"режим {ap['mode']}")) if flag)
                reasons.append('Требуется Hold и Disarmed, сейчас: ' + now)
            if not self.clients or not all(c.service_is_ready() for c, _, _ in self.clients.values()):
                missing = [name for name, (c, _, _) in self.clients.items() if not c.service_is_ready()]
                reasons.append('Нет всех сервисов управления и остановки'
                               + (': ' + ', '.join(str(m) for m in missing) if missing else ''))
            return reasons

    def link_reasons(self, owner, s):
        """Расшифровка блокировки «связь оператора, датчики, контроллер» по отдельным причинам."""
        ap, reasons = s['ap'], []
        if not owner:
            reasons.append('Вкладка пульта не назвала себя. Обновите страницу пульта')
        elif getattr(self, 'last_client', None) != owner:
            reasons.append('Управление закреплено за другой вкладкой пульта. Закройте лишние вкладки')
        age = time.monotonic() - self.pulse
        if age > self.pulse_timeout:
            reasons.append('Нет пульса вкладки пульта: %s при допуске %d мс. Проверьте Wi-Fi и не сворачивайте вкладку'
                           % ('ещё не было' if self.pulse <= 0 else '%d мс' % round(age * 1000),
                              round(self.pulse_timeout * 1000)))
        if not ap['connected']:
            reasons.append('Нет связи с Pixhawk: статус не приходит дольше 1,25 с')
        elif ap['failsafe']:
            reasons.append('Pixhawk в защитном режиме (failsafe): %s' % list(ap['failsafe']))
        if not s['stack_running']:
            gone = list(s.get('dead_windows') or []) + list(s.get('missing_windows') or [])
            reasons.append('Не все процессы на Orange Pi работают' + (': ' + ', '.join(gone) if gone else ''))
        elif not s['verified_ekf']:
            reasons.append('Система запущена только с датчиками, без управления с EKF')
        if not s['fresh']:
            rates = s.get('sensors') or {}
            reasons.append('Данные датчиков не свежие: камера %s Гц, лидар %s Гц, одометрия %s Гц (нужно от 5 Гц)'
                           % (rates.get('camera_hz', '?'), rates.get('scan_hz', '?'), rates.get('odom_hz', '?')))
        if not reasons and not s.get('controller_fault'):
            reasons.append('Проверьте связь оператора, датчики и состояние контроллера')
        return reasons

    def begin(self, owner):
        with self.lock:
            reasons = self.blockers(owner, self.snapshot())
            if reasons:
                raise RuntimeError(' · '.join(reasons))
            self.generation += 1
            self.owner = owner
            self.starting = True
            return self.generation

    def dispatch(self, name, **kw):
        client, service, field = self.clients[name]
        if not client.service_is_ready():
            raise RuntimeError(name + ' недоступен')
        return client.call_async(service.Request(**kw)), field

    def request(self, generation, name, **kw):
        with self.lock:
            if generation != self.generation or not self.owner or not self.live():
                raise RuntimeError('Запуск прерван')
            f, field = self.dispatch(name, **kw)
            self.pending.add(f)
        deadline = time.monotonic() + 2
        while not f.done():
            if time.monotonic() >= deadline or generation != self.generation:
                raise RuntimeError('Нет подтверждения ' + name)
            time.sleep(.02)
        with self.lock:
            self.pending.discard(f)
            if generation != self.generation or not getattr(f.result(), field, False):
                # Сервис сообщает причину отказа кодом. Показываем её оператору по-русски.
                code = str(getattr(f.result(), 'message', '') or '')
                text = self.explain(code) if code else ''
                raise RuntimeError('Отказ ' + name + (': ' + text if text else ''))

    def start(self, owner):
        try:
            generation = self.begin(owner)
        except RuntimeError as exc:
            return dict(ok=False, message=str(exc))
        try:
            self.request(generation, '/lane_control/check_inputs')
            self.request(generation, '/ap/mode_switch', mode=15)
            deadline = time.monotonic()+2
            while self.snapshot()['ap']['mode'] != 15:
                if generation != self.generation or time.monotonic() > deadline or not self.live():
                    raise RuntimeError('Нет свежего статуса Guided')
                time.sleep(.03)
            self.request(generation, '/ap/prearm_check')
            self.request(generation, '/lane_control/check_inputs')
            ap = self.snapshot()['ap']
            if ap['mode'] != 15 or ap['armed']:
                raise RuntimeError('Не подтверждён Guided / Disarmed')
            self.request(generation, '/ap/arm_motors', arm=True)
            deadline = time.monotonic() + 2.5
            while True:
                ap = self.snapshot()['ap']
                if generation != self.generation or not self.live() or time.monotonic() > deadline:
                    raise RuntimeError('Нет подтверждения Guided, Armed и Safety')
                if ap['armed'] and ap['flying'] and ap['mode'] == 15:
                    break
                time.sleep(.03)
            self.request(generation, '/robocar/check_ready')
            # Only LaneControl owns runtime enable, after green or a planned pause.
            self.request(generation, '/lane_control/enable', data=True)
            with self.lock:
                if generation != self.generation or not self.live():
                    raise RuntimeError('Пуск отменён')
                self.starting = False
            return dict(ok=True, message='Контроллер включён')
        except Exception as exc:
            result = self.stop()
            return dict(ok=False, message=str(exc) + '. ' + result['message'])

    def stop(self, sensors_only=False):
        with self.lock:
            self.generation += 1
            self.owner = None
            self.starting = False
            self.stopping = True
            self.latched = True
        with self.stop_lock:
            try:
                result = self.confirm_stop(sensors_only)
            except Exception as exc:
                result = dict(ok=False, message='Стоп не подтверждён. Используйте Safety. ' + str(exc))
            with self.lock:
                self.stopping = False
            self.log(result['message'])
            return result

    def confirm_stop(self, sensors_only):
        if self.publisher:
            try:
                self.publisher(False)
            except Exception as exc:
                self.log(str(exc))
        def safe(ap):
            return (ap['connected'] and ap['mode'] == 4 and ap['armed'] is False
                    and ap['flying'] is False and not ap.get('failsafe'))

        # Only an already stopped vehicle can report a redundant Disarm.
        with self.lock:
            redundant = not self.pending and not sensors_only
        redundant = redundant and safe(self.snapshot()['ap'])
        calls = [('/ap/mode_switch', dict(mode=4)), ('/ap/arm_motors', dict(arm=False))]
        if sensors_only:
            ap = self.snapshot()['ap']
            if (ap['connected'] and ap['mode'] == 4 and not ap['armed']
                    and not ap['flying'] and not self.pending):
                calls = []  # Already safe. Still require a new status below.
        else:
            calls += [('/lane_control/enable', dict(data=False)),
                      ('/robocar/enable_control', dict(data=False))]
        deadline = time.monotonic() + 3
        while True:
            jobs = []
            failures = []
            for name, kw in calls:
                try:
                    jobs.append((name, *self.dispatch(name, **kw)))
                except Exception:
                    failures.append(name)
            with self.lock:
                pending = list(self.pending)
            while time.monotonic() < deadline and (any(not f.done() for _, f, _ in jobs)
                                                   or any(not f.done() for f in pending)):
                time.sleep(.02)
            if pending and all(f.done() for f in pending) and time.monotonic() < deadline:
                with self.lock:
                    self.pending.difference_update(pending)
                continue  # repeat stop after any late start response
            break
        verify_disarmed = False
        for name, f, field in jobs:
            if not f.done():
                failures.append(name + ' (таймаут)')
                continue
            value = getattr(f.result(), field, None)
            if (name == '/ap/arm_motors' and field == 'result'
                    and value is False and redundant):
                verify_disarmed = True
            elif not value:
                failures.append(name + ' (отказ)')
        baseline = self.snapshot()['ap'].get('source_ns', 0)
        after = time.monotonic()
        first = None
        while not failures and not pending and time.monotonic() < deadline:
            ap = self.snapshot()['ap']
            if verify_disarmed and not safe(ap):
                failures.append('статус Pixhawk изменился')
                break
            if not safe(ap):
                first = None
            source = ap.get('source_ns', 0)
            if source < baseline or (first is not None and source < first):
                failures.append('метка времени Pixhawk вернулась назад')
                break
            if (safe(ap) and source > baseline and source > 0
                    and ap['received'] > after and ap['mode'] == 4
                    and ap['armed'] is False and ap['flying'] is False):
                if first is None:
                    first = source
                elif source > first:
                    if not verify_disarmed:
                        return dict(ok=True, message='Подтверждено Hold и Disarmed')
                    return dict(ok=True, message='Повторный Disarm вернул false. '
                                'Hold и Disarmed подтверждены двумя новыми статусами Pixhawk.')
            time.sleep(.03)
        return dict(ok=False, message='Стоп НЕ подтверждён. Примените Safety и проверьте питание. '
                    + ', '.join(failures))
