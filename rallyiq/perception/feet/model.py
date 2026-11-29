"""Foot landmark models run on one player box: ankles, heels and toes.

Two backends, picked by the file:

* ``weights/feet.onnx`` (preferred): **RTMPose halpe26**, a top-down SimCC model (OpenMMLab, code
  Apache-2.0) that gives COCO-17 plus heels, big toes and small toes. It runs with onnxruntime (CoreML
  as an ML Program on a Mac, about 11 ms per player; the outputs match the CPU exactly). On sam's
  amateur footage it keeps planted feet about 40% steadier than BlazePose and puts heel and toe on the
  far player's shoe far more often (``rallyiq/footwork/README.md``). Its ankles also replace the
  full-frame RTMO ankles in footwork (``FootLandmarks.model`` starting with ``rtmpose``). Weights note:
  the body7 / halpe26 checkpoints are trained on a mix of public datasets, one of which (Halpe) has
  non-commercial terms, the same caveat as the RTMO body7 weights used for players.
* ``weights/feet.tflite``: BlazePose GHUM landmarks (MediaPipe, Apache-2.0); a 256x256 crop, 33 landmarks
  of which RallyIQ keeps ankles (27, 28), heels (29, 30) and foot tips (31, 32). Run with LiteRT
  (``pip install ai-edge-litert``). Used when there is no ``feet.onnx``.

``scripts/fetch_weights.sh`` fetches both. ``$RALLYIQ_FOOT_MODEL`` overrides the path (``.onnx`` or
``.tflite``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MODEL_NAME = "blazepose"
RTM_PADDING = 1.25  # top-down box padding, as in the RTMPose reference pipeline
RTM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
RTM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
# keypoint indices (ankle, heel, toe) x (left, right) per output format
RTM_FEET = {26: ((15, 16), (24, 25), (20, 21)),  # halpe26: big toes 20/21, heels 24/25
            133: ((15, 16), (19, 22), (17, 20))}  # COCO-WholeBody (RTMW / DWPose)
INPUT = 256
MARGIN = 0.25  # box padding on each side, as a share of the longer box side
ANKLES, HEELS, TOES = (27, 28), (29, 30), (31, 32)


def is_topdown(path: str) -> bool:
    return str(path).lower().endswith(".onnx")


def model_name(path: str) -> str:
    """``rtmpose-halpe26`` for an ONNX top-down model; ``blazepose-heavy`` / ``blazepose-full`` (told apart
    by size: about 27 MB vs 6 MB) for the TFLite one. Footwork keys on the ``rtmpose`` prefix."""
    if is_topdown(path):
        return "rtmpose-halpe26"
    return f"{MODEL_NAME}-{'heavy' if os.path.getsize(path) > 15_000_000 else 'full'}"


def find_foot_model(explicit: str | None = None) -> str | None:
    """``explicit`` -> ``$RALLYIQ_FOOT_MODEL`` -> ``weights/feet.tflite`` in the repo -> ``~/.cache/rallyiq/weights``."""
    for cand in (explicit, os.environ.get("RALLYIQ_FOOT_MODEL")):
        if cand:
            return cand if os.path.exists(cand) else None
    for root in (Path(__file__).resolve().parents[3] / "weights", Path("~/.cache/rallyiq/weights").expanduser()):
        for name in ("feet.onnx", "feet.tflite"):
            if (root / name).is_file():
                return str(root / name)
    return None


def _interpreter(path: str, threads: int):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # older installs
        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore[no-redef]
        except ImportError:
            from tensorflow.lite import Interpreter  # type: ignore[no-redef]
    return Interpreter(model_path=path, num_threads=threads)


def runtime_available(path: str | None = None) -> bool:
    if path is not None and is_topdown(path):
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False
    for mod in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


class FootLandmarker:
    """``(image_bgr, bbox) -> (3, 2, 3)``: rows ankle / heel / toe, columns left / right, values [x, y, conf]."""

    def __init__(self, model_path: str | None = None, threads: int | None = None):
        path = find_foot_model(model_path)
        if not path:
            raise FileNotFoundError("foot model not found: run scripts/fetch_weights.sh or set RALLYIQ_FOOT_MODEL")
        self.path = path
        self.it = _interpreter(path, threads or min(4, os.cpu_count() or 1))
        self.it.allocate_tensors()
        self._in = self.it.get_input_details()[0]["index"]
        self._out = self.it.get_output_details()[0]["index"]

    def __call__(self, image_bgr: np.ndarray, bbox) -> np.ndarray:
        import cv2

        x1, y1, x2, y2 = (float(v) for v in bbox)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1, 1.0) * (1 + 2 * MARGIN)
        k = INPUT / side
        M = np.array([[k, 0, INPUT / 2 - cx * k], [0, k, INPUT / 2 - cy * k]], dtype=np.float32)
        crop = cv2.warpAffine(image_bgr, M, (INPUT, INPUT), flags=cv2.INTER_LINEAR)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0
        self.it.set_tensor(self._in, x)
        self.it.invoke()
        lm = self.it.get_tensor(self._out).reshape(-1, 5)[:33]
        xy = lm[:, :2] / k + [cx - side / 2, cy - side / 2]
        vis = 1.0 / (1.0 + np.exp(-lm[:, 3]))
        out = np.zeros((3, 2, 3))
        for r, idx in enumerate((ANKLES, HEELS, TOES)):
            for c, j in enumerate(idx):
                out[r, c] = (xy[j, 0], xy[j, 1], vis[j])
        return out


def _affine(center: np.ndarray, size: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    """Box (``center``, ``size`` in px, aspect already fixed) -> model input, no rotation."""
    import cv2

    w, h = out_wh
    src = np.array([center, center + [0, -size[0] / 2], center + [-size[0] / 2, -size[0] / 2]], dtype=np.float32)
    dst = np.array([[w / 2, h / 2], [w / 2, h / 2 - w / 2], [0, h / 2 - w / 2]], dtype=np.float32)
    return cv2.getAffineTransform(src, dst)


class TopDownFeet:
    """RTMPose (SimCC) ONNX run on one player box: ``(image_bgr, bbox) -> (3, 2, 3)`` like ``FootLandmarker``.

    Preprocessing follows the RTMPose reference deployment (rtmlib / mmdeploy, Apache-2.0): box padded by
    1.25 and widened to the model's aspect, affine crop, RGB, mean/std. SimCC decoding: argmax of the x and
    y bins (two bins per pixel), confidence = mean of the two peaks. ``keypoints()`` returns all points."""

    def __init__(self, model_path: str | None = None):
        from ..players.pose import pick_session

        path = find_foot_model(model_path)
        if not path or not is_topdown(path):
            raise FileNotFoundError("top-down foot model (feet.onnx) not found")
        self.path = path
        self.sess, self.provider = pick_session(path)
        shape = self.sess.get_inputs()[0].shape  # 1, 3, H, W
        self.h, self.w = int(shape[2]), int(shape[3])
        self._name = self.sess.get_inputs()[0].name

    def keypoints(self, image_bgr: np.ndarray, bbox) -> np.ndarray:
        import cv2

        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
        s = np.array([max(x2 - x1, 1.0), max(y2 - y1, 1.0)], dtype=np.float32) * RTM_PADDING
        aspect = self.w / self.h
        if s[0] > s[1] * aspect:
            s[1] = s[0] / aspect
        else:
            s[0] = s[1] * aspect
        crop = cv2.warpAffine(image_bgr, _affine(c, s, (self.w, self.h)), (self.w, self.h), flags=cv2.INTER_LINEAR)
        x = ((crop[:, :, ::-1].astype(np.float32) - RTM_MEAN) / RTM_STD).transpose(2, 0, 1)[None]
        sx, sy = self.sess.run(None, {self._name: np.ascontiguousarray(x)})
        sx, sy = sx[0], sy[0]
        px = sx.argmax(-1) / 2.0 / self.w * s[0] + c[0] - s[0] / 2
        py = sy.argmax(-1) / 2.0 / self.h * s[1] + c[1] - s[1] / 2
        conf = 0.5 * (sx.max(-1) + sy.max(-1))
        if len(conf) == 133:  # whole-body SimCC heads are not normalised (peaks around 3-8)
            conf = np.clip(conf / 8.0, 0.0, 1.0)
        return np.stack([px, py, conf], axis=-1)

    def __call__(self, image_bgr: np.ndarray, bbox) -> np.ndarray:
        k = self.keypoints(image_bgr, bbox)
        idx = RTM_FEET.get(len(k))
        if idx is None:
            raise ValueError(f"foot model gives {len(k)} keypoints; expected halpe26 (26) or whole-body (133)")
        out = np.zeros((3, 2, 3))
        for r, pair in enumerate(idx):
            for col, j in enumerate(pair):
                out[r, col] = k[j]
        return out


def load_landmarker(path: str | None = None):
    """The foot model for ``path`` (or the default one): ``TopDownFeet`` for ``.onnx``, else ``FootLandmarker``."""
    found = find_foot_model(path)
    if found and is_topdown(found):
        return TopDownFeet(found)
    return FootLandmarker(found)
