"""Standalone stop for a lost SSH session. Retain telemetry on any failure."""
import sys
import time
from robocar_panel import RobotController

if __name__ == '__main__':
    ctrl = RobotController()
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        s = ctrl.snapshot()
        if s['stack_running'] and s['ap']['connected'] and ctrl.guard.clients:
            required = ['/ap/arm_motors', '/ap/mode_switch']
            if 'runtime' in s['windows']:
                required += ['/lane_control/enable', '/robocar/enable_control']
            if all(k in ctrl.guard.clients and ctrl.guard.clients[k][0].service_is_ready()
                   for k in required):
                break
        time.sleep(.1)
    result = ctrl.stop_stack() if ctrl.snapshot()['stack_running'] else ctrl.emergency_stop()
    print(result['message'])
    sys.exit(0 if result['ok'] else 1)
