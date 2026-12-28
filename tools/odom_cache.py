"""One real measurement, scoped to this boot, configuration and ROS domain."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

TTL = 3600
GROUPS = [
    ['WENC_TYPE', 'WENC_CPR', 'WENC_RADIUS', 'WENC_POS_Y'],
    ['WENC2_TYPE', 'WENC2_CPR', 'WENC2_RADIUS', 'WENC2_POS_Y'],
    ['WENC_POS_X', 'WENC2_POS_X', 'EK3_SRC1_VELXY', 'EK3_SRC1_YAW'],
]


def read_settings(client):
    from rcl_interfaces.srv import GetParameters
    if not client.wait_for_service(timeout_sec=2.0):
        raise ValueError('нет связи с параметрами Pixhawk')
    values = {}
    for names in GROUPS:
        future = client.call_async(GetParameters.Request(names=names))
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not event.wait(1.5):
            future.cancel()
            raise ValueError('нет ответа Pixhawk')
        items = future.result().values
        if len(items) != len(names):
            raise ValueError('неполный ответ Pixhawk')
        for name, item in zip(names, items):
            v = item.integer_value if item.type == 2 else item.double_value
            if item.type not in (2, 3) or not math.isfinite(v):
                raise ValueError(name)
            values[name] = v
    return values


def fingerprint(root, domain, settings):
    digest = hashlib.sha256(json.dumps([str(root), domain, settings], sort_keys=True).encode())
    files = [root / 'tools' / name for name in
             ('robocar_odom_check.py', 'robocar_start.sh', 'odom_cache.py', 'robocar_panel.py')]
    files += [root / p / 'config/robocar10.yaml' for p in
              ('src/autorace_67', 'install/autorace_67/share/autorace_67')]
    for folder in (Path.home() / 'ardu_ws/src/robocar_runtime',
                   Path.home() / 'ardu_ws/install/robocar_runtime'):
        if not folder.is_dir():
            raise ValueError(str(folder))
        files.extend(sorted(p for p in folder.rglob('*') if p.suffix in ('.py', '.yaml', '.yml')))
    for path in files:
        digest.update(str(path).encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class Cache:
    def __init__(self, path, boot):
        self.path = path
        self.boot = boot

    def clear(self):
        self.path.unlink(missing_ok=True)

    def save(self, result, signature, measured, ap_time):
        if result.get('ok') is not True or result.get('target_m') != .5:
            raise ValueError('нет успешного замера')
        data = dict(boot=self.boot, result=result, measured=measured, signature=signature,
                    ap_offset=measured-ap_time)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=self.path.parent, delete=False) as f:
            try:
                json.dump(data, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name, self.path)
            finally:
                Path(f.name).unlink(missing_ok=True)

    def load(self, signature, now, ap_time):
        try:
            data = json.loads(self.path.read_text())
            result = data['result']
            measured = data['measured']
            if (data['boot'] == self.boot and data['signature'] == signature
                    and 0 <= now-measured < TTL
                    and abs(now-ap_time-data['ap_offset']) < 2
                    and result['ok'] is True and result['target_m'] == .5
                    and .425 <= result['forward_m'] <= .575
                    and .425 <= result['displacement_m'] <= .575):
                return measured+TTL, result
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            pass
        return 0, None
