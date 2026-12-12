import math

import numpy as np

from rallyiq.perception.shuttle import flight3d as F3
from rallyiq.perception.shuttle.ownership import CourtOwnership


def _camera():
    f, w, h = 1400.0, 1920, 1080
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    C = np.array([3.05, -6.0, 4.0])  # behind the near baseline, 4 m up
    target = np.array([3.05, 8.0, 0.0])
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    t = -R @ C
    return F3.Camera(K, R, t), w, h


def _img_to_court(cam):
    Hc = cam.K @ np.stack([cam.R[:, 0], cam.R[:, 1], cam.t], 1)  # court (x, y, 1) -> image
    return np.linalg.inv(Hc).tolist()


def test_camera_from_homography_recovers_centre():
    cam, w, h = _camera()
    got = F3.Camera.from_homography(_img_to_court(cam), w, h).refine(_img_to_court(cam), w, h)
    assert np.allclose(got.C, cam.C, atol=0.15)


def _flight(cam, p0, v0, n=40, fps=30.0):
    steps = np.arange(n)
    X = F3.simulate(np.r_[p0, v0], steps, fps)[0]
    return list(range(100, 100 + n)), cam.project(X).tolist()


def test_flight_over_our_court_is_inside():
    cam, w, h = _camera()
    geo = F3.FlightGeometry(_img_to_court(cam), w, h, 30.0)
    fr, xy = _flight(cam, np.array([3.0, 1.5, 2.5]), np.array([0.5, 14.0, 6.0]))
    r = geo.flight(fr, xy)
    assert r["inside"] > 0.8 and r["rms"] < 2.0
    assert r["rms_box"] - r["rms"] < 1.0


def test_flight_on_next_court_is_outside():
    cam, w, h = _camera()
    geo = F3.FlightGeometry(_img_to_court(cam), w, h, 30.0)
    fr, xy = _flight(cam, np.array([-5.0, 1.5, 2.5]), np.array([0.3, 14.0, 6.0]))  # 5 m left of our court
    r = geo.flight(fr, xy)
    assert r["inside"] < 0.2 and r["off_x"] > 2.0
    assert r["rms_box"] > r["rms"] + 3.0


def test_ownership_uses_3d_without_players():
    cam, w, h = _camera()
    geo = F3.FlightGeometry(_img_to_court(cam), w, h, 30.0)
    own = CourtOwnership(None, 30.0, w, geometry=lambda f: geo)
    assert own
    fr, xy = _flight(cam, np.array([-5.0, 1.5, 2.5]), np.array([0.3, 14.0, 6.0]))
    z_out = own.logit(fr, [tuple(p) for p in xy], [], concurrency=0.3)
    fr, xy = _flight(cam, np.array([3.0, 1.5, 2.5]), np.array([0.5, 14.0, 6.0]))
    z_in = own.logit(fr, [tuple(p) for p in xy], [], concurrency=0.3)
    assert z_out is not None and z_in is not None and z_out > z_in + 2.0
    assert math.isfinite(z_out)
