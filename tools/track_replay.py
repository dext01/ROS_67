"""Evaluate independent camera observations. No ROS, actuator or network calls."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1] / 'src' / 'autorace_67'
sys.path.insert(0, str(PACKAGE))
from autorace_67.control import paired_tape_error
from autorace_67.start import _light, brake_stripes
from autorace_67.end import _bar_across_lane
from autorace_67.middle import parking_mouth, divider_cells, parking_cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--peer', action='store_true', help='Replay only: other camera mount')
    args = parser.parse_args()
    cfg = yaml.safe_load((PACKAGE / 'config/robocar10.yaml').read_text())['lane_control']['ros__parameters']
    bounds = [[np.array(cfg[k+'_'+end], np.uint8) for end in ('low', 'high')]
              for k in ('yellow', 'white')]
    roi = [.21, .33, .28, .425] if args.peer else cfg['light_roi']
    horizon = 202. if args.peer else cfg['tape_horizon_480']
    geometry = (np.deg2rad(115), .20, .065)
    seen = set()
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout)
    out.writerow(['run', 'frame', 'light', 'dual', 'error', 'stripes', 'bay', 'bar_veto'])
    for path in sorted(args.folder.rglob('*')):
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg') or not path.is_file():
            continue
        key = hashlib.sha256(path.read_bytes()).digest()
        if key in seen:
            continue
        seen.add(key)
        frame = cv2.imread(str(path))
        if frame is None:
            print('Unreadable:', path.name, file=sys.stderr)
            continue
        red, green = _light(frame, roi)
        err = paired_tape_error(frame, *bounds, True, horizon=horizon)
        dual = paired_tape_error(frame, *bounds, horizon=horizon)
        bay = ''
        if len(parking_cells(frame, *geometry)) == 2:
            bay = 'blue'
        elif divider_cells(frame, *geometry):
            bay = 'dividers'
        elif parking_mouth(frame, *geometry):
            bay = 'mouth'
        out.writerow([path.parent.name, path.stem, 'stop' if red else 'green' if green else '?',
                      dual, err, brake_stripes(frame), bay,
                      _bar_across_lane(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))])
    if not seen:
        parser.error('No images found')


if __name__ == '__main__':
    main()
