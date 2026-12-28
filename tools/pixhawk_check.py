"""Read-only MAVLink check for an ArduRover bench. No commands or GCS heartbeat."""
import argparse
from collections import Counter
import json
import math
import os
import select
import sys
import time

# MAV_MODE_FLAG_SAFETY_ARMED and MAV_SYS_STATUS_SENSOR_MOTOR_OUTPUTS
ARMED = 1 << 7
OUTPUTS = 1 << 15
HOLD = 4
GAP = 3.0
TYPES = ('HEARTBEAT', 'SYS_STATUS', 'SYSTEM_TIME', 'BUTTON_CHANGE', 'STATUSTEXT')


class Check:
    def __init__(self):
        self.last = {}
        self.count = Counter()
        self.faults = set()
        self.boot_ms = None
        self.start = None
        self.previous = None

    def fail(self, reason):
        if reason not in self.faults:
            print('STOP', reason, file=sys.stderr, flush=True)
            self.faults.add(reason)

    def update(self, row, now):
        if not math.isfinite(now):
            raise ValueError('invalid time')
        if self.start is None:
            self.start = now
        if self.previous is not None and now < self.previous:
            self.fail('clock_regression')
        self.previous = now
        self.check_age(now)
        kind = row['mavpackettype']
        if kind == 'HEARTBEAT':
            if (row['type'], row['autopilot']) != (10, 3):
                self.fail('unexpected_autopilot')
            if row['base_mode'] & ARMED:
                self.fail('armed')
                self.count['armed'] += 1
            if row['custom_mode'] != HOLD:
                self.fail('mode_not_hold')
        elif kind == 'SYS_STATUS':
            if not row['onboard_control_sensors_present'] & OUTPUTS:
                self.fail('outputs_unknown')
            if row['onboard_control_sensors_enabled'] & OUTPUTS:
                self.fail('outputs_enabled')
                self.count['outputs_enabled'] += 1
        elif kind == 'SYSTEM_TIME':
            boot = row['time_boot_ms']
            if self.boot_ms is not None and boot < self.boot_ms:
                self.fail('boot_time_regression')
            self.boot_ms = boot
        elif kind == 'STATUSTEXT' and '/APM/LOGS' in row['text']:
            self.fail('autopilot_log_error')
        self.last[kind] = now
        self.count[kind] += 1

    def check_age(self, now):
        if self.start is None:
            self.start = now
        for kind in ('HEARTBEAT', 'SYS_STATUS'):
            if now - self.last.get(kind, self.start) > GAP:
                self.fail(kind.lower() + '_timeout')

    def finish(self):
        for kind in ('HEARTBEAT', 'SYS_STATUS'):
            if self.count[kind] < 3 or self.last[kind] - self.start < 2:
                self.fail(kind.lower() + '_insufficient')
        print(json.dumps({'counts': dict(self.count), 'faults': sorted(self.faults)}))
        return int(bool(self.faults))


def live(args, check):
    import fcntl
    import termios
    import tty
    from serial.tools.list_ports import comports
    from pymavlink.dialects.v20 import ardupilotmega as mav

    ports = [p.device for p in comports() if p.serial_number == args.serial]
    if len(ports) != 1:
        raise ValueError('Expected exactly one matching USB serial number')
    port = ports[0].replace('/dev/tty.', '/dev/cu.')
    if sys.platform == 'darwin':
        import subprocess
        for cmd in (['pgrep', '-ix', 'QGroundControl'],
                    ['lsof', port, port.replace('/dev/cu.', '/dev/tty.')]):
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 1:
                raise RuntimeError('Close other serial clients first')
    fd = os.open(port, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    try:
        fcntl.ioctl(fd, termios.TIOCEXCL)
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd, termios.TCSANOW)
            termios.tcflush(fd, termios.TCIFLUSH)
            parser = mav.MAVLink(None)
            parser.robust_parsing = True
            start = time.monotonic()
            check.check_age(start)
            while time.monotonic() - start < args.seconds:
                check.check_age(time.monotonic())
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                data = os.read(fd, 8192)
                if not data:
                    raise OSError('USB disconnected')
                for msg in parser.parse_buffer(data) or []:
                    if (msg.get_srcSystem(), msg.get_srcComponent()) != (1, 1):
                        continue
                    if msg.get_type() in TYPES:
                        check.update(msg.to_dict(), time.monotonic())
            check.check_age(time.monotonic())
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, old)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--serial', help='USB serial number of the Pixhawk')
    source.add_argument('--replay', help='JSONL from the USB telemetry recorder')
    parser.add_argument('--seconds', default=15, type=int, choices=range(5, 301), metavar='5..300')
    args = parser.parse_args()
    check = Check()
    if args.replay:
        with open(args.replay, encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                check.update(row, row['utc_epoch'])
    else:
        live(args, check)
    return check.finish()


if __name__ == '__main__':
    sys.exit(main())
