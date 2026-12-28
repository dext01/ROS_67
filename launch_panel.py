"""Mac launcher for the Robocar 10 operator panel. No motion commands."""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time
import threading
import urllib.request

ROOT = Path(__file__).resolve().parent
HOST = '10.2.9.77'
SSID = 'AutoRace_2026'
LABEL = 'local.robocar10.panel.demo'
URL = 'http://127.0.0.1:8080/'
NET = '/usr/sbin/networksetup'
REMOTE = """bash -lc 'set -e
if [ "$(hostname -s)" != robocar-10 ]; then
  echo "Имя платы не совпадает с robocar-10. Запуск отменён." >&2
  exit 22
fi
if ! cd "$HOME/robocar10-releases/current" || [ ! -f install/setup.bash ] || [ ! -f tools/robocar_panel.py ]; then
  echo "Сначала установите сборку без парковки на Orange Pi." >&2
  exit 23
fi
release=$(sha256sum SHA256SUMS | cut -d" " -f1)
# The repository adds pytest.ini and updates README.md. The controller is identical.
if [ "$release" != 289b4629de9a1467f3dab8a13b3dff444e474c5e1371d8009381bedfdbd34b54 ] &&
   [ "$release" != 08d515ab0c4d5f6a3a355e83d7231e1f8cfc7a20d4bbcd604ae073b10f2cba42 ]; then
  echo "На №10 другая сборка. Используйте пульт из её комплекта."
  exit 24
fi
sha256sum --quiet -c SHA256SUMS
echo "Robocar №10 · прямой маршрут · 10 с · правый шлагбаум"
if curl --max-time 2 -fsS http://127.0.0.1:8080/api/status >/dev/null 2>&1; then
  panel=$(pgrep -u "$(id -u)" -fx "python3 tools/robocar_panel.py --host 127[.]0[.]0[.]1 --port 8080 --domain-id 13 --pulse-timeout 3[.]0" || true)
  if [ -z "$panel" ] || [ "$(readlink "/proc/$panel/cwd")" != "$(pwd -P)" ]; then
    echo "Не удалось подтвердить версию работающего пульта."
    exit 25
  fi
  echo "Подключён действующий пульт №10"
  while kill -0 "$panel" 2>/dev/null; do sleep 2; done
  exit 0
fi
source /opt/ros/lyrical/setup.bash
source "$HOME/ardu_ws/install/setup.bash"
source install/setup.bash
export ROS_DOMAIN_ID=13 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
exec python3 tools/robocar_panel.py --host 127.0.0.1 --port 8080 --domain-id 13 --pulse-timeout 3.0'"""


def read(*args):
    return sp.run(args, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True, timeout=6).stdout.strip()


def listener():
    return read('/usr/sbin/lsof', '-nP', '-t', '-iTCP:8080', '-sTCP:LISTEN')


def status():
    try:
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with http.open(URL + 'api/status', timeout=1) as res:
            data = json.load(res)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TimeoutError):
        return {}


def mirror_status(proc):
    """Append status on the Mac only. A GET never claims the operator heartbeat."""
    try:
        dest = Path.home() / 'Desktop' / 'робот' / 'telemetry-10'
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = dest / (time.strftime('%Y%m%d-%H%M%S-') + str(proc.pid) + '.jsonl')
        with path.open('x', encoding='utf-8', buffering=1) as out:
            print('Копия показаний пульта', path)
            previous = None
            while proc.poll() is None:
                data = status()
                if data.get('demo') is False:
                    # stop_detail: первичная причина остановки от узла. 26.12 в 17:44 копия на Mac
                    # была единственной записью, а причины в ней не было.
                    sample = {k: data.get(k) for k in ('stage', 'ap', 'sensors', 'windows', 'controller_fault',
                                                        'pulse_age_ms', 'pulse_timeout_ms', 'fresh',
                                                        'dead_windows', 'missing_windows',
                                                        'stop_detail', 'record', 'light', 'motion', 'gate', 'start_pitch')}
                    event = data.get('logs', [])[-1:]
                    if event != previous:
                        sample['events'] = event
                        previous = event
                else:
                    sample = {'online': False}
                sample['mac_time'] = round(time.time(), 3)
                out.write(json.dumps(sample, ensure_ascii=False) + '\n')
                time.sleep(.5)
    except (OSError, ValueError) as exc:
        print('Не удалось сохранить копию показаний пульта на Mac.', exc)


def demo_process():
    pid = listener()
    if not pid:
        return None
    if not pid.isdigit() or status().get('demo') is not True:
        raise RuntimeError('Порт 8080 занят. Другой пульт или программу не закрывал.')
    cmd = read('/bin/ps', '-ww', '-p', pid, '-o', 'command=')
    if not re.search(r'(?:^|[ /])robocar_panel\.py --demo(?: |$)', cmd):
        raise RuntimeError('Не удалось подтвердить процесс демо. Закройте его вручную.')
    service = read('/bin/launchctl', 'list', LABEL)
    managed = re.search(r'"PID"\s*=\s*'+pid+r';', service) is not None
    return int(pid), managed


def close_demo():
    target = demo_process()
    if not target:
        return
    pid, managed = target
    if managed:
        sp.run(['/bin/launchctl', 'remove', LABEL], check=True)
    else:
        os.kill(pid, signal.SIGTERM)
    for _ in range(30):
        if not listener():
            print('Демопульт закрыт.')
            return
        time.sleep(.15)
    raise RuntimeError('Порт 8080 не освободился. Подключение отменено.')


def on_network(dev):
    ip = read('/usr/sbin/ipconfig', 'getifaddr', dev)
    return ip.startswith('10.2.9.') and ('interface: ' + dev) in read('/sbin/route', '-n', 'get', HOST)


def wifi():
    ports = read(NET, '-listallhardwareports')
    match = re.search(r'Hardware Port: Wi-Fi\s+Device: (en\d+)', ports)
    if not match:
        raise RuntimeError('Не найден Wi-Fi на Mac.')
    dev = match.group(1)
    if on_network(dev):
        return
    print('Подключаюсь к', SSID)
    if read(NET, '-getairportpower', dev).endswith('Off'):
        sp.run([NET, '-setairportpower', dev, 'on'], check=True, timeout=10)
    sp.run([NET, '-setairportnetwork', dev, SSID], timeout=25)
    for _ in range(20):
        if on_network(dev):
            return
        time.sleep(.7)
    raise RuntimeError('Нет маршрута к роботу по Wi-Fi. Выберите AutoRace_2026 на Mac и повторите запуск.')


def run():
    pid = listener()
    if pid.isdigit() and status().get('demo') is False:
        cmd = read('/bin/ps', '-ww', '-p', pid, '-o', 'command=')
        if '127.0.0.1:8080:127.0.0.1:8080' in cmd and 'orangepi@'+HOST in cmd:
            print('Пульт уже подключён. Используйте открытую вкладку', URL)
            return
    demo_process()
    wifi()
    close_demo()
    print('Подключаюсь к orangepi@' + HOST + '. При первом входе сверьте ключ платы.')
    proc = sp.Popen(['/usr/bin/ssh', '-tt', '-o', 'StrictHostKeyChecking=yes',
                     '-o', 'ExitOnForwardFailure=yes', '-o', 'ConnectTimeout=8',
                     '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2',
                     '-L', '127.0.0.1:8080:127.0.0.1:8080', 'orangepi@'+HOST, REMOTE])
    try:
        while proc.poll() is None:
            time.sleep(.7)
            if listener() != str(proc.pid):
                continue
            data = status()
            if data.get('demo') is False and 'readiness' in data and proc.poll() is None:
                print('Пульт робота запущен. Оставьте терминал и вкладку открытыми.', URL)
                threading.Thread(target=mirror_status, args=(proc,), daemon=True).start()
                # Sleep assertions expire with this exact SSH tunnel. No fake heartbeats.
                try:
                    sp.Popen(['/usr/bin/caffeinate', '-di', '-w', str(proc.pid)])
                    print('Пока открыт туннель, Mac не засыпает от бездействия. Держите вкладку на экране.')
                except OSError as exc:
                    print('Не удалось предотвратить сон Mac.', exc)
                sp.run(['/usr/bin/open', URL])
                proc.wait()
                break
        if proc.returncode:
            raise RuntimeError('SSH завершился. Проверьте сообщение выше и адрес робота.')
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == '__main__':
    print('Robocar №10 · Пульт по Wi-Fi')
    with (ROOT / 'panel.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Пульт уже запускается или открыт. Используйте существующую вкладку.')
        try:
            run()
        except KeyboardInterrupt:
            sys.exit('Подключение завершено.')
        except (RuntimeError, OSError, sp.SubprocessError) as exc:
            sys.exit(str(exc))
