"""Top-down foot model (RTMPose halpe26) backend: SimCC decoding back to image pixels, and footwork using
its ankles in place of the full-frame pose model's."""

from __future__ import annotations

import numpy as np

from rallyiq import contracts as c
from rallyiq.footwork import Footwork
from rallyiq.footwork.tracks import topdown_ankles
from rallyiq.perception.feet.model import RTM_FEET, TopDownFeet, is_topdown, model_name

from test_footwork import FPS, Script, ankle_px, calibration, events, tracks


class _FakeSession:
    """SimCC heads with one peak per keypoint at the given input-pixel positions (two bins per pixel)."""

    def __init__(self, pts: np.ndarray, w: int, h: int):
        self.pts, self.w, self.h = pts, w, h

    def run(self, _names, _feed):
        k = len(self.pts)
        sx = np.zeros((1, k, self.w * 2), dtype=np.float32)
        sy = np.zeros((1, k, self.h * 2), dtype=np.float32)
        for i, (x, y) in enumerate(self.pts):
            sx[0, i, int(round(x * 2))] = 0.9
            sy[0, i, int(round(y * 2))] = 0.7
        return [sx, sy]


def _fake(pts_in: np.ndarray, w: int = 192, h: int = 256) -> TopDownFeet:
    m = TopDownFeet.__new__(TopDownFeet)
    m.w, m.h, m._name, m.path = w, h, "input", "feet.onnx"
    m.sess = _FakeSession(pts_in, w, h)
    return m


def test_simcc_points_map_back_to_the_frame():
    # box 100 x 200 px at (500, 300): padded x1.25 to 125 x 250, already 192:256 = 0.75 ... width grows to 187.5
    bbox = [450.0, 200.0, 550.0, 400.0]
    pts = np.zeros((26, 2))
    pts[:] = [96.0, 128.0]  # crop centre -> box centre
    pts[24] = [0.0, 0.0]  # left heel at the crop's top-left -> box centre minus half the padded size
    m = _fake(pts)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    k = m.keypoints(img, bbox)
    assert np.allclose(k[15, :2], [500.0, 300.0], atol=1e-3)
    assert np.allclose(k[24, :2], [500.0 - 187.5 / 2, 300.0 - 250.0 / 2], atol=1e-3)
    assert np.isclose(k[15, 2], 0.8)
    feet = m(img, bbox)  # rows ankle / heel / toe, columns left / right
    assert feet.shape == (3, 2, 3)
    assert np.allclose(feet[1, 0, :2], k[RTM_FEET[26][1][0], :2])


def test_backend_is_picked_by_the_file():
    assert is_topdown("weights/feet.onnx") and not is_topdown("weights/feet.tflite")
    assert model_name("weights/feet.onnx") == "rtmpose-halpe26"


def _feet(trk: c.PlayerTracks, model: str, offset_px: float = 0.0) -> c.FootLandmarks:
    frames = []
    for pf in trk.frames:
        ps = []
        for p in pf.players:
            k = np.asarray(p.keypoints)
            ank = [[float(k[j, 0]) + offset_px, float(k[j, 1]), 0.9] for j in (15, 16)]
            ps.append(c.PlayerFeet(player_id=p.player_id, track_id=p.track_id, ankle=ank, heel=ank, toe=ank))
        frames.append(c.FeetFrame(frame=pf.frame, t_ms=pf.t_ms, players=ps))
    return c.FootLandmarks(video_id=trk.video_id, model=model, frames=frames)


def test_topdown_ankles_only_from_a_topdown_model():
    n = 60
    trk = tracks({"P1": Script(n, [2.0, 3.0], [3.0, 3.0])}, n)
    assert topdown_ankles(_feet(trk, "blazepose-heavy:feet.tflite")) == {}
    got = topdown_ankles(_feet(trk, "rtmpose-halpe26:feet.onnx"))
    assert len(got) == n and got[(0, "P1")].shape == (2, 3)


def test_footwork_uses_the_steadier_topdown_ankles():
    """Noisy full-frame ankles, clean top-down ankles: the planted-foot jitter follows the top-down model."""
    n = 120
    sc = Script(n, [2.0, 3.0], [3.0, 3.0])
    noisy = tracks({"P1": sc}, n, noise_px=3.0)
    clean = tracks({"P1": sc}, n, noise_px=0.2)
    ev = events([], n)
    base = Footwork(ev, noisy, calibration(n), FPS)
    blaze = Footwork(ev, noisy, calibration(n), FPS, _feet(clean, "blazepose-heavy:feet.tflite"))
    topd = Footwork(ev, noisy, calibration(n), FPS, _feet(clean, "rtmpose-halpe26:feet.onnx"))
    assert np.isclose(blaze.jitter["P1"], base.jitter["P1"])
    assert topd.jitter["P1"] < 0.5 * base.jitter["P1"]
    # and the floor points come from the top-down ankles
    r = topd.runs[0]
    want = ankle_px([2.0, 3.0])
    assert abs(float(np.median(r.ankle[:, 0, 0])) - want[0]) < 1.0
