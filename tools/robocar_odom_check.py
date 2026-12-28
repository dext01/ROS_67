#!/usr/bin/env python3
"""Read-only 50 cm manual roll verification for Pixhawk EKF (/ap/pose/filtered)."""

import argparse
import json
import math
import sys
import time


def yaw_from_quat(q):
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def evaluate_series(poses, target_m=0.50, tol_pct=15.0):
    """Evaluate a list of (t, x, y, yaw) samples against a straight roll of target_m."""
    if len(poses) < 2:
        return {'ok': False, 'reason': 'not_enough_samples', 'samples': len(poses)}
    if (not all(math.isfinite(v) for row in poses for v in row)
            or not (target_m > 0 and 0 < tol_pct <= 15)):
        return {'ok': False, 'reason': 'invalid_input'}
    _, x0, y0, yaw0 = poses[0]
    _, x1, y1, yaw1 = poses[-1]
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    # Forward projection along initial heading (ENU yaw)
    forward = dx * math.cos(yaw0) + dy * math.sin(yaw0)
    lateral = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
    max_step = 0.0
    max_gap = 0.0
    lateral_peak = max(abs(-(x-x0)*math.sin(yaw0) + (y-y0)*math.cos(yaw0))
                       for _, x, y, _ in poses)
    yaw_peak = max(abs(math.remainder(y-yaw0, 2*math.pi)) for _, _, _, y in poses)
    for i in range(1, len(poses)):
        dt = poses[i][0] - poses[i - 1][0]
        if dt <= 0:
            return {'ok': False, 'reason': 'clock_discontinuity'}
        step = math.hypot(poses[i][1] - poses[i - 1][1], poses[i][2] - poses[i - 1][2])
        max_step = max(max_step, step)
        max_gap = max(max_gap, dt)
    err_pct = (dist - target_m) / target_m * 100.0 if target_m > 0 else 0.0
    ok = (
        abs(err_pct) <= tol_pct
        and abs(forward-target_m) <= target_m*tol_pct/100
        and lateral_peak <= 0.05 and yaw_peak <= math.radians(10)
        and max_step < 0.15
        and max_gap < 0.5
    )
    return {
        'ok': ok,
        'samples': len(poses),
        'target_m': round(target_m, 4),
        'displacement_m': round(dist, 4),
        'forward_m': round(forward, 4),
        'max_lateral_m': round(lateral_peak, 4),
        'max_heading_deg': round(math.degrees(yaw_peak), 1),
        'lateral_m': round(lateral, 4),
        'error_pct': round(err_pct, 2),
        'yaw_start_deg': round(math.degrees(yaw0), 1),
        'yaw_end_deg': round(math.degrees(yaw1), 1),
        'max_step_m': round(max_step, 4),
        'max_gap_s': round(max_gap, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=float, default=0.50, help='Target manual roll distance in metres')
    parser.add_argument('--duration', type=float, default=12.0, help='Recording window in seconds')
    parser.add_argument('--tolerance', type=float, default=15.0, help='Allowed distance error in percent')
    args = parser.parse_args()

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from ardupilot_msgs.msg import Status
    from geometry_msgs.msg import PoseStamped

    rclpy.init()
    node = rclpy.create_node('robocar10_odom_check')
    poses = []
    status_state = {'seen': False, 'armed': None, 'mode': None}

    def on_status(msg):
        status_state['stamp'] = time.monotonic()
        status_state['seen'] = True
        status_state['fault'] = bool(msg.armed or msg.flying or msg.failsafe or msg.mode != 4)
        status_state['armed'] = bool(msg.armed)
        status_state['mode'] = int(msg.mode)

    def on_pose(msg):
        p = msg.pose.position
        q = msg.pose.orientation
        if not .98 < sum(v*v for v in (q.x,q.y,q.z,q.w)) < 1.02:
            status_state['invalid_pose'] = True
            return
        if all(math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w)):
            poses.append((time.monotonic(), float(p.x), float(p.y), yaw_from_quat(q)))

    node.create_subscription(Status, '/ap/status', on_status, qos_profile_sensor_data)
    node.create_subscription(PoseStamped, '/ap/pose/filtered', on_pose, qos_profile_sensor_data)

    try:
        # Wait up to 4s to confirm Hold + Disarmed before recording.
        wait_end = time.monotonic() + 4.0
        while rclpy.ok() and time.monotonic() < wait_end and not status_state['seen']:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not status_state['seen']:
            print(json.dumps({'ok': False, 'reason': 'no_ap_status'}, ensure_ascii=False))
            return 2
        if status_state['fault']:
            print(json.dumps({
                'ok': False,
                'reason': 'must_be_hold_and_disarmed',
                'armed': status_state['armed'],
                'mode': status_state['mode'],
            }, ensure_ascii=False))
            return 2

        poses.clear()
        pose_wait = time.monotonic() + 3.0
        while rclpy.ok() and time.monotonic() < pose_wait and not poses:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not poses:
            print(json.dumps({'ok': False, 'reason': 'no_pose_stream'}, ensure_ascii=False))
            return 2
        poses[:] = [poses[-1]]
        print(f'Запись {args.duration:.0f} с: плавно прокатите робота вперёд на {args.target:.2f} м...',
              file=sys.stderr, flush=True)
        end = time.monotonic() + args.duration
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
            if status_state['fault'] or time.monotonic()-status_state['stamp'] > 1.5:
                print(json.dumps({'ok': False, 'reason': 'unsafe_or_stale_status'}, ensure_ascii=False))
                return 2

        if (status_state.get('invalid_pose') or not poses or
                poses[-1][0]-poses[0][0] < args.duration - 1.0 or
                time.monotonic()-poses[-1][0] > .5):
            print(json.dumps({'ok': False, 'reason': 'incomplete_pose_stream'}))
            return 2
        result = evaluate_series(poses, target_m=args.target, tol_pct=args.tolerance)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result['ok'] else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
