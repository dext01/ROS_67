"""Fixed camera profile on No. 10. All positions are in metres."""
import math

import numpy as np
import pytest

from autorace_67 import bay_vision as vision
from autorace_67.bibika import ParkingTarget
from test_bibika import fixture

NORTH = math.pi / 2


def model():
    cfg = dict(fixture()[0].cfg, park_horizon_px=199.)
    return ParkingTarget(cfg), cfg


def scene(monkeypatch, hide=(), centre=.03, width=.52, length=.68, glare=False):
    def floor(frame, x, y, *args, **kwargs):
        d = frame["travel"]
        edge = .235 - d
        across = abs(x-centre)
        zone = (y >= edge) & (y < edge+length)
        blue = (across < width/2) & zone
        white = (((across >= width/2) & (across < width/2+.02) & zone)
                 | ((y >= edge+length) & (across < width/2+.02)))
        if glare:
            stripe = (abs(x) < .025) & (y > .62-d)
            white |= stripe
            blue &= ~stripe
        visible = np.ones_like(blue)
        for part in hide:
            visible &= {"left": x > -.18, "right": x < .18,
                        "start": y > .34-d, "back": y < edge+length-.065,
                        "paint": np.zeros_like(blue)}[part]
        return blue & visible, white & visible, visible, blue & visible
    monkeypatch.setattr(vision, "floor", floor)


def observe(p, n=4, start=0., heading=NORTH, frozen=False):
    p.initial = p.target = .5
    f = {"travel": 0.}
    for i in range(n):
        p.update(f if frozen else f.copy(), .5, heading, 0., start+i*.1)
    return p.confirmed(start+(n-1)*.1)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("end", ["start", "back", "neither"])
@pytest.mark.parametrize("centre", [-.03, .03])
def test_one_edge_and_either_endpoint(monkeypatch, side, end, centre):
    p, cfg = model()
    scene(monkeypatch, [side] + ([] if end=="neither" else [end]), centre)
    assert observe(p)
    assert p.side_source == ("right" if side=="left" else "left")
    assert p.target == pytest.approx(.5+centre, abs=.006)
    assert p.entrance == pytest.approx(.235, abs=.009)
    assert p.back == pytest.approx(.915, abs=.009)
    assert bool(p.starts) == (end!="start")
    assert bool(p.ends) == (end!="back")
    goal = p.stop_depth(cfg, .09)
    assert goal == pytest.approx(.235+.34+.0915-.045, abs=.009)
    tail, wheel, nose = p.longitudinal(goal+cfg["park_coast_m"], NORTH)
    assert tail > .025 and wheel > .055 and nose > .025
    assert not p.confirmed(1.)


@pytest.mark.parametrize("hide", [("left", "right"), ("paint",), ("start", "back"),
                                  ("left", "start", "back"), ("right", "start", "back")])
def test_missing_reference(monkeypatch, hide):
    scene(monkeypatch, hide)
    assert not observe(model()[0])


def test_regression_glare(monkeypatch):
    scene(monkeypatch, glare=True)
    p, _ = model()
    assert observe(p)
    assert p.side_source == "both" and p.back_source == "flanks"
    assert p.back == pytest.approx(.915, abs=.008)


@pytest.mark.parametrize("width", [.39, .44, .61, .66])
def test_contradictory_width(monkeypatch, width):
    scene(monkeypatch, width=width)
    assert not observe(model()[0])


def test_contradiction_cannot_expire_into_permission(monkeypatch):
    p, _ = model()
    scene(monkeypatch, length=.49)
    assert not observe(p)
    scene(monkeypatch, hide=["back"])
    assert not observe(p, start=1.)


def test_one_edge_heading_and_prior(monkeypatch):
    scene(monkeypatch, ["left"])
    assert not observe(model()[0], heading=NORTH-.2)
    scene(monkeypatch, ["right"], centre=.09)
    assert not observe(model()[0])


def test_independent_frames(monkeypatch):
    scene(monkeypatch, ["left", "back"])
    assert not observe(model()[0], n=2)
    assert not observe(model()[0], frozen=True)


def test_motion_after_lock(monkeypatch):
    p, cfg = model()
    scene(monkeypatch, ["left","back"])
    assert observe(p)
    for j in range(1, 65):
        d = j*.01
        p.update({"travel":d}, .50, NORTH, d, .30+j*.1)
        assert p.confirmed(.30+j*.1), d
    assert p.back == pytest.approx(.915, abs=.009)
    assert p.stop_depth(cfg, .09) <= cfg["park_reverse_limit_m"]-.09-.08
    assert not p.ends


def test_automatic_pitch_does_not_assume_static_calibration():
    _, cfg = model()
    assert not ParkingTarget(dict(cfg, auto_start_pitch=True)).use_dimensions

@pytest.mark.parametrize("hide", [("left",), ("right",), ("back",), ("left","back")])
def test_clipped_edge_at_end_of_drive(monkeypatch, hide):
    # Fold the calibrated camera field into the ideal paint masks.
    p, cfg = model()
    original = vision.floor
    scene(monkeypatch, hide, centre=0.)
    masks = vision.floor
    yaw = math.radians(87.9)
    frame = np.zeros((480,640,3), np.uint8)
    view = None

    def crop(f, x, y, *args, **kwargs):
        nonlocal view
        if view is None:
            view = original(frame, x, y, *args, **kwargs)[2]
        return tuple(a & view for a in masks(f, x, y))

    monkeypatch.setattr(vision, "floor", crop)
    assert observe(p, heading=yaw)
    for j in range(1,64):
        d = j*.01
        p.update({"travel":d}, .5, yaw, d, .3+j*.1)
        assert p.confirmed(.3+j*.1), d
    assert d >= p.stop_depth(cfg,.09)
    # A short fragment cannot initialise a new parking manoeuvre.
    fresh, _ = model()
    fresh.initial = fresh.target = .5
    for i in range(4):
        fresh.update({"travel":.63}, .5, yaw, .63, i*.1)
    if "right" in hide:
        assert not fresh.confirmed(.3)
