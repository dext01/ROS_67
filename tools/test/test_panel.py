"""Fault injection without ROS services, SSH, or access to a drive."""
from concurrent.futures import Future
from types import SimpleNamespace
import threading
import time
from unittest.mock import Mock

import pytest
from drive_guard import DriveGuard
from robocar_odom_check import evaluate_series
from robocar_panel import RobotController


@pytest.mark.parametrize('x,y,turn,expected', [
    (.5, 0, 0, True), (.01, .50, 0, False), (.50, .09, 0, False),
    (-.5, 0, 0, False), (.5, 0, .4, False), (.2, 0, 0, False)])
def test_roll(x, y, turn, expected):
    poses = [(i*.1, x*i/10, y*i/10, turn*i/10) for i in range(11)]
    assert evaluate_series(poses)['ok'] is expected


def test_bad_time_and_gaps():
    for dt in (0, -.1, .8):
        assert not evaluate_series([(dt*i, i*.05, 0, 0) for i in range(11)])['ok']


def bench():
    ap = dict(mode=4, armed=False, flying=False, failsafe=[], connected=True)
    state = dict(ap=ap, fresh=True, verified_ekf=True, stack_running=True)
    def snapshot():
        ap['received'] = time.monotonic()
        ap['source_ns'] = int(ap['received']*1e9)
        return state
    g = DriveGuard(snapshot, lambda _: None)
    g.clients = {'test': (Mock(), None, None)}
    g.qualified_until = time.monotonic()+60
    g.heartbeat('browser')
    calls = []
    def dispatch(name, **kw):
        calls.append((name, kw))
        if 'mode' in kw:
            ap['mode'] = kw['mode']
        if 'arm' in kw:
            ap['armed'] = ap['flying'] = kw['arm']
        f = Future()
        f.set_result(SimpleNamespace(success=True))
        return f, 'success'
    g.dispatch = dispatch
    return g, calls, state


def test_confirmation_and_no_duplicate_runtime_enable():
    g, calls, _ = bench()
    assert g.start('browser')['ok']
    assert not any('enable_control' in name for name, _ in calls)
    assert g.stop()['ok']
    assert not g.start('browser')['ok']


def test_stop_rejects_missing_services():
    g, _, _ = bench()
    g.dispatch = Mock(side_effect=TimeoutError())
    assert not g.stop()['ok']
    assert g.dispatch.call_count == 4


def test_operator_missing_or_stale():
    g, calls, state = bench()
    assert not g.start('other')['ok']
    g.pulse -= 1
    assert not g.start('browser')['ok']
    g.heartbeat('browser')
    state['fresh'] = False
    assert not g.start('browser')['ok']
    assert not calls


def test_stop_cancels_inflight_start():
    g, calls, _ = bench()
    dispatch = g.dispatch
    pending = Future()
    reached = threading.Event()
    def slow(name, **kw):
        if name == '/ap/prearm_check':
            reached.set()
            return pending, 'success'
        return dispatch(name, **kw)
    g.dispatch = slow
    thread = threading.Thread(target=g.start, args=('browser',))
    thread.start()
    assert reached.wait(1)
    threading.Timer(.08, pending.set_result, [SimpleNamespace(success=True)]).start()
    assert g.stop()['ok']
    thread.join(2)
    assert not thread.is_alive()
    assert not any(kw.get('arm') or kw.get('data') for _, kw in calls)


def test_no_confirmation_on_cached_hold(monkeypatch):
    g, _, state = bench()
    state['ap']['received'] = 0
    g.snapshot = lambda: state
    clock = iter(range(1000))
    import drive_guard
    monkeypatch.setattr(drive_guard, 'time', SimpleNamespace(monotonic=lambda:next(clock), sleep=lambda _:None))
    assert not g.stop()['ok']


def test_demo():
    c = RobotController(demo=True)
    assert not c.start_race()['ok']
    assert c.start_stack()['ok']
    assert not c.start_race()['ok']
    assert c.run_odom_check()['ok']
    assert c.stop_stack()['ok']
    assert c.start_stack(verified_ekf=True)['ok']
    assert c.start_race()['ok']
    assert c.emergency_stop()['ok']
    assert c.stop_stack()['ok']


def test_wifi_loss_forces_stop_and_does_not_restart():
    g, calls, state = bench()
    g.publisher = Mock()
    assert g.start('browser')['ok']
    g.watch_once()
    g.publisher.assert_called_with(True)
    g.pulse -= 1
    events = []
    g.log = lambda text: events.append((text, state['ap']['armed']))
    g.watch_once()
    assert any('нет пульса вкладки' in text and not armed for text, armed in events)
    g.publisher.assert_called_with(False)
    assert g.latched and not state['ap']['armed']
    assert state['ap']['mode'] == 4
    g.heartbeat('browser')
    assert not g.start('browser')['ok']


def test_controller_fault_stops_drive():
    g, _, state = bench()
    g.publisher = Mock()
    assert g.start('browser')['ok']
    state['controller_fault'] = True
    events = []
    g.log = events.append
    g.watch_once()
    assert any('ошибка контроллера' in text and 'нет пульса' not in text for text in events)
    assert g.latched and not state['ap']['armed']


def test_sensor_shutdown_is_read_only_in_hold():
    g, calls, _ = bench()
    assert g.stop(sensors_only=True)['ok']
    assert not calls


def test_failed_repeat_invalidates_distance_check():
    c = RobotController(demo=True)
    c.start_stack()
    c.demo = False
    c.guard.qualified_until = time.monotonic() + 900
    c._ros_cmd = Mock(return_value=(124, 'timeout'))
    assert not c.run_odom_check()['ok']
    assert c.guard.qualified_until == 0


def test_custom_pulse_timeout():
    g, _, state = bench()
    g.pulse_timeout = 1.5
    g.pulse -= 1.0
    assert g.live()
    g.pulse -= 0.7
    assert not g.live()


def test_status_poll_does_not_deadlock_watchdog():
    c = RobotController(demo=True)
    polling = threading.Event()
    completed = threading.Event()
    original = c.guard.pulse_age_ms

    def read_age():
        polling.set()
        return original()

    c.guard.pulse_age_ms = read_age

    def watchdog():
        with c.guard.lock:
            reader = threading.Thread(target=c.snapshot, daemon=True)
            reader.start()
            if not polling.wait(2):
                return
            c.snapshot()
        reader.join(2)
        if not reader.is_alive():
            completed.set()

    threading.Thread(target=watchdog, daemon=True).start()
    assert completed.wait(5)


def panel_without_link(rc=0):
    c = RobotController(demo=True)
    c.start_stack()
    c.demo = False
    c.guard.qualified_until = time.monotonic()+900
    c._ros_cmd = Mock(return_value=(rc, ''))
    return c


@pytest.mark.parametrize('rc', [0, 1, 124])
def test_tmux_cleanup_never_confirms_drive_stop(rc):
    c = panel_without_link(rc)
    result = c.force_stop_stack(power_removed=True)
    assert result['ok'] == (rc == 0)
    assert result['stop_confirmed'] is False
    assert '|| true' not in c._ros_cmd.call_args.args[0]
    s = c.snapshot()
    assert s['stack_running'] == (rc != 0)
    assert s['stage'] == 'stop_unconfirmed'
    assert s['ap']['armed'] is None and not s['ap']['connected']
    assert c.guard.latched and not s['ekf_ttl_s']
    assert not c.start_stack()['ok']
    assert not c.start_race('browser')['ok']


@pytest.mark.parametrize('reason', ['confirmation', 'live', 'owner', 'starting', 'stopping', 'pending'])
def test_cleanup_interlocks(reason):
    c = panel_without_link()
    if reason == 'live':
        c.state['ap'].update(received=time.monotonic(), armed=True)
    elif reason == 'pending':
        c.guard.pending.add(Future())
    elif reason != 'confirmation':
        setattr(c.guard, reason, True)
    assert not c.force_stop_stack(power_removed=reason != 'confirmation')['ok']
    c._ros_cmd.assert_not_called()
    assert c.snapshot()['stack_running']


def test_recovered_armed_telemetry_remains_visible_after_failed_cleanup():
    c = panel_without_link(1)
    c.force_stop_stack(power_removed=True)
    c.state['ap'].update(received=time.monotonic(), armed=True)
    snap = c.snapshot()
    assert snap['ap']['connected'] and snap['ap']['armed']
    assert snap['stage'] == 'stop_unconfirmed'
    assert not c.start_race('browser')['ok']


def demo_runtime(race=True):
    c = RobotController(demo=True)
    assert not c.run_odom_check()['ok']
    assert not c.start_stack(True)['ok']
    assert c.start_stack()['ok']
    assert not c.check_ready()['ok']
    assert c.run_odom_check()['ok']
    assert 3595 <= c.snapshot()['ekf_ttl_s'] <= 3600
    assert not c.start_stack(True)['ok']
    c.stop_stack()
    assert c.start_stack(True, race)['ok']
    c.handle_diag('{"start_pitch":{"ready":true,"locked":false,"row":247.6,"delta_deg":0.0}}')
    return c


@pytest.mark.parametrize('block', ['latched', 'controller_fault', 'pending', 'starting',
                                   'stopping', 'owner', 'other_tab', 'flying', 'expired'])
def test_readiness_and_start_share_interlocks(block):
    c = demo_runtime()
    c.demo = False
    for rate in (c._cam, c._scan, c._odom):
        rate.age = lambda: .01
        rate.hz = lambda: 10.
    c.guard.clients = {'fake': (Mock(), None, None)}
    c.state['ap']['received'] = time.monotonic()
    c.guard.heartbeat('tab')
    assert c.status('tab')['readiness']['ok']
    if block == 'controller_fault':
        c.state[block] = True
    elif block == 'pending':
        c.guard.pending.add(Future())
    elif block == 'flying':
        c.state['ap']['flying'] = True
    elif block == 'other_tab':
        c.guard.heartbeat('other')
    elif block == 'expired':
        c.guard.qualified_until = 0
    else:
        setattr(c.guard, block, True)
    assert not c.check_ready('tab')['ok']
    with pytest.raises(RuntimeError):
        c.guard.begin('tab')


@pytest.mark.parametrize('name', ['controller', 'runtime', 'agent', 'lidar', 'camera'])
def test_dead_and_missing_processes(name):
    c = demo_runtime()
    rows = [w+'|0' for w in c.state['windows'] if w != name]
    c._update_windows('\n'.join(rows+[name+'|1']))
    s = c.status('tab')
    assert not s['stack_running'] and not s['verified_ekf']
    assert name not in s['windows'] and name in s['dead_windows']
    assert not s['readiness']['ok']
    c._update_windows('\n'.join(rows))
    assert name in c.snapshot()['missing_windows']
    c._update_windows('\n'.join(rows+[name+'|0']))
    assert c.snapshot()['stack_running']


def test_demo_lane_concurrent_start_and_stop():
    from concurrent.futures import ThreadPoolExecutor
    c = demo_runtime(False)
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(lambda i: c.start_race(str(i))['ok'], range(4))) == 1
    end = time.monotonic()+1
    while c.snapshot()['stage'] != 'lane_only' and time.monotonic() < end:
        time.sleep(.01)
    assert c.snapshot()['stage'] == 'lane_only'
    assert not c.check_ready()['ok']
    c.emergency_stop()
    assert not c._demo_thread.is_alive()
    c.stop_stack()
    s = c.status('tab')
    assert not s['readiness']['ok'] and not s['verified_ekf']
    assert not s['busy'] and not s['windows'] and not s['odom_test']
    assert not c.start_race()['ok']


def test_demo_expired_roll_blocks_start():
    c = demo_runtime()
    c.guard.qualified_until = 0
    assert not c.start_race()['ok']


@pytest.mark.parametrize('case', ['ok', 'armed', 'pending', 'disconnected', 'stale',
                                  'one', 'failsafe', 'other_failure', 'timeout', 'changed'])
def test_redundant_disarm(monkeypatch, case):
    import drive_guard
    g, calls, state = bench()
    ap = state['ap']
    tick = iter(i / 10 for i in range(500))
    monkeypatch.setattr(drive_guard, 'time', SimpleNamespace(
        monotonic=lambda: next(tick), sleep=lambda _: None))
    if case == 'pending':
        g.pending.add(Future())
    ap.update(armed=case == 'armed', connected=case != 'disconnected',
              failsafe=['fault'] if case == 'failsafe' else [])
    def read():
        now = drive_guard.time.monotonic()
        ap['received'] = 0 if case == 'stale' else (min(now, 0.3) if case == 'one' else now)
        ap['source_ns'] = int(ap['received']*1e9)
        if case == 'changed' and now > .3:
            ap['armed'] = True
        return state
    g.snapshot = read
    dispatch = g.dispatch
    def send(name, **kw):
        if name == '/ap/arm_motors':
            assert kw == {'arm': False}
            f = Future()
            if case != 'timeout':
                f.set_result(SimpleNamespace(result=False))
            return f, 'result'
        if name == '/robocar/enable_control' and case == 'other_failure':
            raise TimeoutError()
        return dispatch(name, **kw)
    g.dispatch = send
    assert g.stop()['ok'] == (case == 'ok')
    assert g.latched

@pytest.mark.parametrize('ekf', [False, True])
def test_unowned_arm(ekf):
    g,calls,s=bench()
    s['verified_ekf']=ekf
    s['ap'].update(mode=15, armed=True, flying=True)
    g.watch_once()
    assert g.unexpected_arm and g.latched and not g.qualified_until
    assert ('/ap/mode_switch',{'mode':4}) in calls
    assert ('/ap/arm_motors',{'arm':False}) in calls
    assert not any(opts.get('arm') or opts.get('data') for _,opts in calls)
    assert not s['ap']['armed']
    g.latched=False
    g.qualified_until=time.monotonic()+500
    assert g.blockers('browser',s)

def test_idle_safe_no_commands():
    g,calls,s=bench()
    g.watch_once()
    assert not calls and not g.unexpected_arm


def test_rejected_measure_in_runtime_preserves_valid_roll():
    c = demo_runtime()
    c._update_windows('agent|0\nbag|0\ncamera|0\ncontroller|0\nlidar|0\nruntime|0')
    before = c.guard.qualified_until
    result = c.run_odom_check()
    assert not result['ok'] and 'только датчиков' in result['reason']
    assert c.guard.qualified_until == before
    s = c.status('tab')
    assert s['verified_ekf'] and s['ekf_ttl_s'] > 0
    assert 'bag' in s['windows'] and s['readiness']['ok']


def test_recording_state_is_independent_of_runtime():
    c = demo_runtime()
    c._update_windows('agent|0\ncamera|0\ncontroller|0\nlidar|0\nruntime|0\nbag|1')
    s = c.status('tab')
    assert s['verified_ekf'] and 'bag' not in s['windows'] and 'bag' in s['dead_windows']
    c._update_windows('agent|0\nbag|0\ncamera|0\ndescription|0\nlidar|0')
    s = c.status('tab')
    assert not s['verified_ekf'] and 'bag' in s['windows']
    assert not s['readiness']['ok']


@pytest.mark.parametrize('stopped', [True, False])
def test_bag_finalized_after_drive_stop_only(stopped):
    c = RobotController(demo=True)
    c._update_windows('agent|0\ncamera|0\ncontroller|0\nlidar|0\nruntime|0\nbag|0')
    c.demo = False
    calls = []
    def stop(**kwargs):
        calls.append('stop')
        return {'ok': stopped}
    def run(cmd, timeout):
        calls.append('close_bag' if 'robocar:bag C-c' in cmd else 'shutdown')
        return 0, ''
    c.guard.stop = stop
    c._ros_cmd = run
    assert c.stop_stack()['ok'] == stopped
    assert calls == (['stop', 'close_bag', 'shutdown'] if stopped else ['stop'])


# ---------------------------------------------------------------- Restart: причины блокировок и остановок
def ready_panel():
    c = demo_runtime()
    c.demo = False
    for rate in (c._cam, c._scan, c._odom):
        rate.age = lambda: .01
        rate.hz = lambda: 10.
    c.guard.clients = {'/lane_control/enable': (Mock(), None, None)}
    c.state['ap']['received'] = time.monotonic()
    c.guard.heartbeat('tab')
    assert c.status('tab')['readiness']['ok']
    return c


def failed_checks(c, owner='tab'):
    return [item['name'] for item in c.status(owner)['readiness']['checks'] if not item['ok']]


@pytest.mark.parametrize('block,words', [
    ('other_tab', ['другой вкладкой']),
    ('no_owner', ['не назвала себя']),
    ('pulse', ['Нет пульса вкладки', 'при допуске 1500 мс']),
    ('pixhawk', ['Нет связи с Pixhawk']),
    ('failsafe', ['failsafe', '[21]']),
    ('sensors', ['камера 2.0 Гц', 'нужно от 5 Гц']),
    ('process', ['Обязательные процессы работают: нет lidar']),
    ('armed', ['Требуется Hold и Disarmed', 'Armed', 'тяга разрешена', 'режим 15']),
    ('roll', ['Нужен новый замер 50 см']),
    ('service', ['Нет всех сервисов', '/lane_control/enable']),
    ('starting', ['идёт пуск']),
    ('stopping', ['идёт остановка']),
])
def test_each_block_names_its_own_reason(block, words):
    c = ready_panel()
    owner = 'tab'
    if block == 'other_tab':
        c.guard.heartbeat('other')
    elif block == 'no_owner':
        owner = None
    elif block == 'pulse':
        c.guard.pulse -= 5
    elif block == 'pixhawk':
        c.snapshot = (lambda snap=c.snapshot: (lambda: {**snap(), 'ap': {**snap()['ap'], 'connected': False}}))()
        c.guard.snapshot = c.snapshot
    elif block == 'failsafe':
        c.state['ap']['failsafe'] = [21]
    elif block == 'sensors':
        c._cam.hz = lambda: 2.
    elif block == 'process':
        c._update_windows('\n'.join(w + '|0' for w in c.state['windows'] if w != 'lidar') + '\nlidar|1')
    elif block == 'armed':
        c.state['ap'].update(armed=True, flying=True, mode=15)
    elif block == 'roll':
        c.guard.qualified_until = 0
    elif block == 'service':
        c.guard.clients['/lane_control/enable'][0].service_is_ready.return_value = False
    else:
        setattr(c.guard, block, True)
    text = ' | '.join(failed_checks(c, owner))
    assert text and all(word in text for word in words), text
    with pytest.raises(RuntimeError) as refusal:
        c.guard.begin(owner)
    if block != 'process':                                # там отказ по связи: процессы видит пульт
        assert all(word in str(refusal.value) for word in words)


def test_stop_cause_reaches_operator():
    import json
    c = ready_panel()
    detail = dict(reason='mission_stop', stage_before='BUMPS_ZIGZAG', blackbox='/home/orangepi/robocar_logs/blackbox/stop_1',
                  text='Миссия остановила робота: разметка не видна дольше допустимого', v_odom=.08,
                  primary=dict(code='vision_timeout'), extra='не хранится')
    c.handle_stop_detail(json.dumps(detail, ensure_ascii=False))
    assert c.state['stop_detail']['text'] == detail['text'] and 'extra' not in c.state['stop_detail']
    assert any('Первичная причина остановки: Миссия остановила робота' in line and 'BUMPS_ZIGZAG' in line
               for line in c.logs)
    assert any('Последние кадры камеры сохранены' in line for line in c.logs)
    # Причина видна, пока стадия — эта остановка, и в списке блокировок после неё.
    assert c.snapshot()['cause_ru'] == ''
    c.state['stage'] = 'mission_stop'
    c.state['controller_fault'] = True
    assert c.snapshot()['cause_ru'] == detail['text']
    assert any('Последняя остановка: Миссия остановила робота' in name for name in failed_checks(c))
    c.handle_stop_detail('не JSON')
    assert c.state['stop_detail']['text'] == detail['text']


def test_watchdog_log_carries_the_primary_cause():
    g, _, state = bench()
    g.publisher = Mock()
    assert g.start('browser')['ok']
    state['controller_fault'] = True
    state['stop_detail'] = dict(text='Лидар: препятствие в защитной зоне перед роботом')
    events = []
    g.log = events.append
    g.watch_once()
    assert any('ошибка контроллера: Лидар: препятствие' in text for text in events)


def test_finish_stops_and_latches_without_fault_label():
    g, _, state = bench()
    g.publisher = Mock()
    assert g.start('browser')['ok']
    state.update(controller_fault=True, stop_detail=dict(reason='finished'))
    events = []
    g.log = events.append
    g.watch_once()
    assert g.latched and not state['ap']['armed'] and state['ap']['mode'] == 4
    assert any('штатная остановка на финише' in text for text in events)
    assert not any('ошибка контроллера' in text for text in events)


def test_record_failure_is_visible_and_clears_on_fresh_data():
    import json
    c = RobotController(demo=True)
    c.handle_diag(json.dumps(dict(frames=10, record_enabled=False, record_error='disk full')))
    record = c.snapshot()['record']
    assert record['error'] == 'disk full' and record['enabled'] is False
    c.handle_diag(json.dumps(dict(frames=11, record_enabled=True, record_error=None)))
    assert 'error' not in c.snapshot()['record']


def test_record_counter_and_reset_on_new_session():
    import json
    c = RobotController(demo=True)
    c.handle_diag(json.dumps(dict(frames=120, dropped=2, launches=3, stage='SLALOM_BOXES')))
    assert c.snapshot()['record'] == dict(frames=120, dropped=2, launches=3)
    c.handle_stop_detail(json.dumps(dict(reason='obstacle', text='x')))
    assert c.start_stack()['ok']
    snap = c.snapshot()
    assert snap['record'] is None and snap['stop_detail'] is None and snap['cause_ru'] == ''


def test_every_stop_code_has_russian_text():
    from autorace_67.reasons import REASON_RU
    from robocar_panel import STAGE_RU, reason_ru
    for code in ('obstacle', 'lane_lost', 'mission_stop', 'mission_error', 'time_limit', 'camera_stale',
                 'scan_stale', 'odom_stale', 'operator_timeout', 'autopilot_not_ready', 'rear_obstacle',
                 'scan_invalid', 'camera_obscured', 'finish_unconfirmed', 'restart_stack_required'):
        assert code in STAGE_RU, code
        assert reason_ru(code) and reason_ru(code) != code
        assert all('а' <= ch.lower() <= 'я' or not ch.isalpha() or ch in 'ёЁ' or ch.isascii() for ch in reason_ru(code))
    assert set(REASON_RU) >= {'obstacle', 'lane_lost', 'mission_stop'}


def test_refused_service_is_explained_in_russian():
    g, _, _ = bench()
    def dispatch(name, **kw):
        f = Future()
        f.set_result(SimpleNamespace(success=False, message='lane_lost'))
        return f, 'success'
    g.dispatch = dispatch
    g.generation = 1
    g.owner = 'browser'
    with pytest.raises(RuntimeError) as failure:
        g.request(1, '/lane_control/enable', data=True)
    assert 'lane_lost' in str(failure.value) and any('а' <= ch <= 'я' for ch in str(failure.value).split(':', 1)[1])


def test_operator_sees_whether_the_stop_light_was_recognised():
    import json
    c = RobotController(demo=True)
    c.state['stage'] = 'wait_green'
    c.handle_diag(json.dumps(dict(light=dict(stop_seen=False, stop_now=False, green_frames=0, side='left'))))
    assert 'НЕ распознан' in c.snapshot()['hint_ru'] and 'слева' in c.snapshot()['hint_ru']
    c.handle_diag(json.dumps(dict(light=dict(stop_seen=True, stop_now=True, green_frames=0, side='left'))))
    assert 'распознан, жду зелёный' in c.snapshot()['hint_ru']
    c.state['stage'] = 'SPRINT_STRIPES'
    c.handle_diag(json.dumps(dict(frames=3)))
    assert c.snapshot()['hint_ru'] == ''


def test_operator_sees_a_robot_that_does_not_move():
    import json
    c = RobotController(demo=True)
    c.state['stage'] = 'BUMPS_ZIGZAG'
    c.handle_diag(json.dumps(dict(motion=dict(state='command_without_motion', waited_s=2.4))))
    assert c.snapshot()['hint_ru'] == 'Нет движения 2.4 с: в /ap/cmd_vel есть команда, одометрия не показывает движения'
    c.handle_diag(json.dumps(dict(motion=dict(state='resume_no_output', waited_s=1.2))))
    assert 'на выходе runtime команды нет' in c.snapshot()['hint_ru']
    c.handle_diag(json.dumps(dict(motion=dict(state='ok'))))
    assert c.snapshot()['hint_ru'] == ''


def test_operator_sees_whether_the_lidar_sees_the_gate_flag():
    """У шлагбаума пульт говорит, видит ли лидар флажок: без него проезд открыт не будет."""
    import json
    c = RobotController(demo=True)
    c.state['stage'] = 'gate_wait'
    c.handle_diag(json.dumps(dict(gate_lidar_saw_closed=False, gate_flag_points=0, gate_body_points=0,
                                  gate_flag_side_m=None, gate_lidar_alive=True)))
    assert 'флажок опущенной стрелы НЕ видит' in c.snapshot()['hint_ru']
    c.handle_diag(json.dumps(dict(gate_lidar_saw_closed=True, gate_flag_points=10, gate_body_points=10,
                                  gate_flag_side_m=-0.078, gate_lidar_alive=True)))
    assert 'видит флажок опущенной стрелы (10 точек, 8 см справа от оси)' in c.snapshot()['hint_ru']
    c.handle_diag(json.dumps(dict(gate_lidar_saw_closed=True, gate_flag_points=0, gate_body_points=0,
                                  gate_flag_side_m=None, gate_lidar_alive=True)))
    assert 'подтверждаю открытие' in c.snapshot()['hint_ru']
    c.handle_diag(json.dumps(dict(gate_lidar_saw_closed=True, gate_flag_points=0, gate_body_points=0,
                                  gate_flag_side_m=None, gate_lidar_alive=False)))
    assert 'лидар не видит ничего' in c.snapshot()['hint_ru']
    c.state['stage'] = 'TO_FINISH'
    assert c.snapshot()['hint_ru'] == ''



def test_late_positive_arm_answer_after_stop_is_stopped_again():
    """Оператор нажал «Стоп», пока запрос Arm ещё в пути. Ответ «взведено» приходит позже,
    автопилот уже Armed. Останов обязан повториться после этого ответа и кончиться Disarmed."""
    g, calls, state = bench()
    dispatch = g.dispatch
    late = Future()
    sent = threading.Event()

    def slow(name, **kw):
        if name == '/ap/arm_motors' and kw.get('arm') is True:
            sent.set()
            return late, 'success'
        return dispatch(name, **kw)

    def late_answer():
        state['ap']['armed'] = state['ap']['flying'] = True      # команда всё-таки исполнилась
        calls.append(('late answer', {}))
        late.set_result(SimpleNamespace(success=True))

    g.dispatch = slow
    starter = threading.Thread(target=g.start, args=('browser',))
    starter.start()
    assert sent.wait(1)
    threading.Timer(.08, late_answer).start()
    assert g.stop()['ok']
    starter.join(3)
    assert not starter.is_alive()
    after = calls[calls.index(('late answer', {})) + 1:]
    assert ('/ap/mode_switch', {'mode': 4}) in after and ('/ap/arm_motors', {'arm': False}) in after
    assert state['ap']['mode'] == 4 and state['ap']['armed'] is False and state['ap']['flying'] is False
    assert not any(kw.get('data') is True for _, kw in calls)   # ни узел, ни runtime не включались
    assert g.latched and not g.start('browser')['ok']          # новый старт только после перезапуска


@pytest.mark.parametrize('armed,flying', [(True, False), (False, True)])
def test_armed_or_flying_alone_outside_a_session_is_an_emergency(armed, flying):
    """Вне сессии авария — и одиночный Armed, и одиночный Flying. Ни один не игнорируется."""
    g, calls, state = bench()
    state['ap'].update(mode=4, armed=armed, flying=flying)
    g.watch_once()
    assert g.unexpected_arm and g.latched and not g.qualified_until
    assert ('/ap/mode_switch', {'mode': 4}) in calls and ('/ap/arm_motors', {'arm': False}) in calls
    assert not any(kw.get('arm') or kw.get('data') for _, kw in calls)
    assert g.blockers('browser', state)

def test_pitch_missing_valid_expired_and_restored():
    c = demo_runtime()
    c.demo = False
    for rate in (c._cam, c._scan, c._odom):
        rate.age = lambda: .01
        rate.hz = lambda: 10.
    c.guard.clients = {'fake': (Mock(), None, None)}
    c.state['ap']['received'] = time.monotonic()
    c.guard.heartbeat('tab')
    for invalid in ('{}','{"start_pitch":{"ready":false,"reason":"lines"}}'):
        c.handle_diag(invalid)
        snap = c.status('tab')
        assert not snap['readiness']['ok']
        assert 'Наклон камеры' in str(snap['readiness'])
    c.handle_diag('{"start_pitch":{"ready":true,"row":247.6,"delta_deg":0.0}}')
    assert c.status('tab')['readiness']['ok']
    c.state['start_pitch']['received'] -= 1.5
    assert c.snapshot()['start_pitch']['reason'] == 'stale'
    assert not c.status('tab')['readiness']['ok']
    c.state['race_mode'] = False
    assert c.snapshot()['start_pitch'] is None
    assert c.status('tab')['readiness']['ok']
