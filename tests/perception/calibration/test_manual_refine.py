import numpy as np
import pytest

pytest.importorskip("cv2")

from rallyiq.contracts import CalibrationSegment, CourtCalibration  # noqa: E402
from rallyiq.contracts.geometry import homography_from_corners  # noqa: E402
from rallyiq.perception.calibration import court_model as cm  # noqa: E402
from rallyiq.perception.calibration.homography import project  # noqa: E402
from rallyiq.perception.calibration.stage import SNAP_NOTE, apply_manual, refine_manual  # noqa: E402

from .synthetic import Camera, Scene, keypoint_error, render  # noqa: E402

W = cm.COURT_WIDTH


def _manual(corners):
    seg = CalibrationSegment(start_frame=0, end_frame=100, homography=homography_from_corners(corners),
                             image_corners=[list(map(float, c)) for c in corners], method="manual",
                             confidence=1.0, status="ok", notes=["4 corners picked by user"])
    return CourtCalibration(video_id="v", segments=[seg])


def _err(seg, H_true, size):
    H = np.linalg.inv(np.asarray(seg.homography, float))
    return keypoint_error(H / H[2, 2], H_true, size)


def test_sloppy_clicks_are_snapped_to_the_lines():
    cam = Camera((W / 2, -6, 6))
    img, H_true = render(Scene(cam))
    clicks, _ = project(H_true, np.array(list(cm.CORNERS.values())))
    before, after = [], []
    for seed in range(5):
        sloppy = clicks + np.random.default_rng(seed).normal(0, 4.0, clicks.shape)  # rough web-page clicks
        cal = _manual(sloppy)
        out = refine_manual(cal, lambda i: img)
        seg = out.segments[0]
        assert any(n.startswith(SNAP_NOTE) for n in seg.notes)
        assert seg.method == "manual" and seg.status == "ok"
        before.append(_err(cal.segments[0], H_true, cam.size))
        after.append(_err(seg, H_true, cam.size))
        # idempotent: a second pass leaves the snapped segment alone
        assert refine_manual(out, lambda i: img).segments[0] == seg
    assert np.mean(after) < 0.5 * np.mean(before)
    assert sum(a < b for a, b in zip(after, before)) >= 4


def test_unreadable_video_keeps_the_clicks():
    cal = _manual([[100, 340], [540, 340], [430, 120], [210, 120]])
    assert refine_manual(cal, lambda i: None) == cal
    assert apply_manual(cal, "/nonexistent/video.mp4") == cal
