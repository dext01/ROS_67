"""No. 10 parking projection, road reflection, confirmation and stop diagnostics."""
import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from autorace_67 import bay_vision as vision, bibika, recorder
from test_bibika import fixture, start_from


def profile():
    cfg = fixture()[0].cfg
    return dict(cfg, park_horizon_px=cfg['fixed_start_horizon_px'])


def test_parking_projection_is_isolated():
    cfg = profile()
    p = bibika.ParkingTarget(cfg)
    assert p.divider_horizon == 195 and p.horizon == 196
    assert cfg['park_horizon_px'] == cfg['fixed_start_horizon_px'] == 199
    for overrides in (dict(park_lens=[]), dict(auto_start_pitch=True),
                      dict(park_horizon_px=201)):
        alt = dict(cfg, **overrides)
        p = bibika.ParkingTarget(alt)
        assert p.divider_horizon == p.horizon == alt['park_horizon_px']


@pytest.mark.parametrize('key', ('park_fixed_divider_px', 'park_fixed_borders_px'))
@pytest.mark.parametrize('value', (186., math.nan, 210.))
def test_invalid_correction_fails(key, value):
    with pytest.raises(RuntimeError, match='projection'):
        bibika.ParkingTarget(dict(profile(), **{key: value}))


@pytest.mark.parametrize('occupied, free', [(1.01, 'left'), (.48, 'right')])
def test_roll_on_no10(monkeypatch, occupied, free):
    # Measured along-road motion and seam coordinates from the manual roll.
    x = [.001, .028, .067, .110, .144, .171, .196, .218, .244, .272]
    old = [.851, .858, .822, .820, .817, .813, .793, .798, .799, .800]
    fixed = [.768, .773, .752, .760, .759, .766, .753, .753, .762, .762]
    def measure(frame, yaw, focal, horizon, lens):
        i = frame[0]
        return (fixed if horizon == 195 else old)[i] - x[i]
    monkeypatch.setattr(vision, 'divider', measure)
    p = bibika.ParkingTarget(profile())
    assert not vision.stationary_divider(x, old)
    for i, east in enumerate(x):
        pts = np.column_stack((occupied-east + np.linspace(-.08, .08, 15), np.full(15,.71)))
        p.observe(object(), pts, east, .015, [i])
    assert p.free == free
    assert p.target == pytest.approx(.76 + (-.27 if free == 'left' else .27), abs=.013)


@pytest.mark.parametrize('bad', ('clipped','patch','blue_road','missing','intact'))
def test_colour_transition_requires_visible_road_and_paint(bad):
    depth = np.arange(.125, 1.10, .005)
    data = np.zeros((len(depth), 45), dtype=bool)
    seen = np.ones_like(data)
    data[29:155] = True
    if bad == 'clipped':
        seen[:29] = False
    elif bad == 'patch':
        data[33:] = False
    elif bad == 'blue_road':
        data[:29] = True
    elif bad == 'missing':
        data[:] = False
    x = vision.entrance_edge(data, seen, 22, depth, 24, 154)
    if bad == 'intact':
        assert x == pytest.approx(.27)
    else:
        assert x is None


def test_failed_search_reports_evidence(monkeypatch):
    m, _, step = start_from(monkeypatch, 'parking')
    m.cfg['park_left_only'] = False  # Automatic mode requires a confirmed side.
    monkeypatch.setattr(vision, 'divider', lambda *_: None)
    step(7, .1)
    with pytest.raises(RuntimeError, match='parking divider not visible'):
        step(8, .29)
    primary = json.loads(json.dumps(m.stop_info))
    assert primary['search']['park_line_frames'] == 0
    assert primary['search']['park_east_m'] == pytest.approx(.29)
    assert primary['search']['park_line_spread_m'] is None


def test_blackbox_flushes_off_control_thread(monkeypatch, tmp_path):
    writes = []
    done = threading.Event()
    caller = threading.get_ident()
    def sync(fd):
        writes.append(threading.get_ident())
        if len(writes) >= 7:
            done.set()
    monkeypatch.setattr(recorder.os, 'fsync', sync)
    r = recorder.FrameRecorder('')
    for i in range(2):
        r.push(np.full((20, 20, 3), 100, np.uint8), 1.+i, 'PARK_SEARCH')
    out = Path(r.dump('mission_error', {'stage':'PARK_SEARCH'}, str(tmp_path), after_s=0))
    assert done.wait(2) and caller not in writes
    assert json.loads((out/'detail.json').read_text())['stage'] == 'PARK_SEARCH'
    assert len([f for f in out.glob('*.jpg') if f.stat().st_size]) == 2

