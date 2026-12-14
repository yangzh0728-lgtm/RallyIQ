"""Where in the hall does a shuttle flight happen? A 3D fit from one camera.

From a single camera a 2D track has no depth, but a shuttle is not a free point: it
flies under gravity and a strong air drag (terminal speed about 6.7 m/s), so the shape
and timing of its image path fix where it can be (MonoTrack, CVPRW 2022, fits the same
model). The floor homography gives the camera (focal length from the pinhole check in
``calibration.homography``, pose from ``K^-1 H``), so we can fit the six numbers of a
flight (start position and velocity) to the image points and ask where the flight is:

* over our court, or beside it (the next court on either side), and
* how much worse the fit gets when it is forced to stay over our court.

A neighbour's rally seen through our air space fits best over the neighbour's court;
forcing it over ours costs pixels. ``FlightGeometry.features`` returns those numbers for
the tracker's ownership test. Pure numpy (no scipy in the production environment).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

G = 9.81
TERMINAL = 6.7  # m/s, feather shuttle
COURT_W, COURT_L = 6.1, 13.4
MARGIN_X, MARGIN_Y = 0.5, 1.5  # metres of run-off a shuttle of ours may still be over
MIN_POINTS = 8
N_DEPTHS = 6  # start depths per fit
SUBSTEPS = 1  # RK4 steps per frame
ITERS = 25
_F_GRID = np.geomspace(0.35, 5.0, 80)


class Camera:
    """Pinhole camera recovered from an image_from_court floor homography."""

    def __init__(self, K: np.ndarray, R: np.ndarray, t: np.ndarray):
        self.K, self.R, self.t = K, R, t
        self.C = -R.T @ t

    @classmethod
    def from_homography(cls, img_to_court: Sequence[Sequence[float]], w: int, h: int) -> Camera | None:
        Hc = np.linalg.inv(np.asarray(img_to_court, dtype=np.float64))  # court -> image
        T = np.array([[1.0, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
        Gm = T @ Hc
        best = None
        for fr in _F_GRID:
            f = fr * w
            r1 = np.array([Gm[0, 0] / f, Gm[1, 0] / f, Gm[2, 0]])
            r2 = np.array([Gm[0, 1] / f, Gm[1, 1] / f, Gm[2, 1]])
            n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
            err = math.hypot(abs(r1 @ r2) / (n1 * n2), math.log(n1 / n2))
            if best is None or err < best[0]:
                best = (err, f)
        if best is None or not np.isfinite(best[0]) or best[0] > 0.3:
            return None
        f = best[1]
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        M = np.linalg.inv(K) @ Hc
        lam = 0.5 * (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        M = M / lam
        if M[2, 2] < 0:  # the court centre must be in front of the camera
            M = -M
        r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
        r3 = np.cross(r1, r2)
        U, _, Vt = np.linalg.svd(np.stack([r1, r2, r3], 1))
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R = U @ np.diag([1, 1, -1]) @ Vt
        cam = cls(K, R, t)
        # World z must point up (camera above the floor); flip the third axis otherwise.
        if cam.C[2] < 0:
            R = R @ np.diag([1.0, 1.0, -1.0])
            cam = cls(K, R, t)
        return cam

    def refine(self, img_to_court, w: int, h: int, iters: int = 30) -> Camera:
        """Closest pinhole (f, R, t) to the homography over a grid of court points (the
        homography fit need not be an exact pinhole)."""
        Hc = np.linalg.inv(np.asarray(img_to_court, dtype=np.float64))
        Hc = Hc * np.sign((Hc @ np.array([COURT_W / 2, COURT_L / 2, 1.0]))[2])
        gx, gy = np.meshgrid(np.linspace(-1, COURT_W + 1, 6), np.linspace(-1, COURT_L + 1, 8))
        P = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1)
        q = (Hc @ P.T).T
        ok = q[:, 2] > 1e-9
        uv = q[ok, :2] / q[ok, 2:3]
        Xw = np.concatenate([P[ok, :2], np.zeros((ok.sum(), 1))], 1)
        sel = (np.abs(uv[:, 0] - w / 2) < 2 * w) & (np.abs(uv[:, 1] - h / 2) < 2 * h)
        uv, Xw = uv[sel], Xw[sel]
        if len(uv) < 6:
            return self

        def rod(rv):
            th = np.linalg.norm(rv)
            if th < 1e-12:
                return np.eye(3)
            k = rv / th
            Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx

        def unrod(R):
            c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
            th = math.acos(c)
            if th < 1e-9:
                return np.zeros(3)
            return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])

        flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(self.R)) or 1.0])
        x = np.concatenate([[math.log(self.K[0, 0])], unrod(self.R @ flip), self.t])

        def res(x):
            f = math.exp(x[0]); K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
            R = rod(x[1:4]) @ flip
            Pc = (R @ Xw.T).T + x[4:7]
            pr = (K @ Pc.T).T
            return ((pr[:, :2] / pr[:, 2:3]) - uv).ravel()

        lam = 1e-3
        r = res(x); c = r @ r
        for _ in range(iters):
            J = np.empty((len(r), 7))
            for j in range(7):
                e = 1e-6 * max(1.0, abs(x[j])); d = x.copy(); d[j] += e
                J[:, j] = (res(d) - r) / e
            A, g = J.T @ J, J.T @ r
            nx = x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            nr = res(nx); ncst = nr @ nr
            if ncst < c:
                x, r, c, lam = nx, nr, ncst, lam / 3
            else:
                lam *= 10
        f = math.exp(x[0])
        cam = Camera(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), rod(x[1:4]) @ flip, x[4:7])
        cam.fit_px = float(np.sqrt(c / len(uv)))
        return cam

    def project(self, X: np.ndarray) -> np.ndarray:
        """(N, 3) court metres (z up) -> (N, 2) image px; NaN behind the camera."""
        P = (self.R @ X.T).T + self.t
        z = P[:, 2:3]
        uv = (self.K @ P.T).T[:, :2] / np.where(z > 1e-6, z, np.nan)
        return uv

    def ray(self, uv: Sequence[float]) -> np.ndarray:
        d = self.R.T @ np.linalg.inv(self.K) @ np.array([uv[0], uv[1], 1.0])
        return d / np.linalg.norm(d)


def simulate(theta: np.ndarray, steps: np.ndarray, fps: float, sub: int | None = None) -> np.ndarray:
    """Positions of shuttles under gravity and quadratic drag (RK4, ``sub`` steps per frame).

    ``theta`` (B, 6) start position and velocity per shuttle; ``steps`` frame offsets from
    the start (ints, increasing, steps[0] = 0). Returns (B, len(steps), 3)."""
    th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    k = G / TERMINAL**2
    gv = np.array([0.0, 0.0, -G])

    def acc(v):
        return gv - k * np.linalg.norm(v, axis=1, keepdims=True) * v

    sub = SUBSTEPS if sub is None else sub
    dt = 1.0 / (fps * sub)
    p, v = th[:, :3].copy(), th[:, 3:].copy()
    steps = np.asarray(steps, dtype=int)
    out = np.empty((len(th), len(steps), 3))
    j = 0
    for s in range(int(steps[-1]) * sub + 1):
        while j < len(steps) and steps[j] * sub == s:
            out[:, j] = p
            j += 1
        if j >= len(steps):
            break
        a1 = acc(v); v2 = v + 0.5 * dt * a1; a2 = acc(v2); v3 = v + 0.5 * dt * a2; a3 = acc(v3); v4 = v + dt * a3
        a4 = acc(v4)
        p = p + dt / 6 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    return out


def _residuals(theta, cam, steps, fps, uv, box, box_w):
    """(B, R) robust residuals for a batch of parameter vectors."""
    X = simulate(theta, steps, fps)
    B, N, _ = X.shape
    pr = cam.project(X.reshape(-1, 3)).reshape(B, N, 2)
    r = (pr - uv[None]).reshape(B, -1)
    r = np.where(np.isfinite(r), r, 500.0)
    if box is not None:
        (x0, x1), (y0, y1) = box
        x, y, z = X[..., 0], X[..., 1], X[..., 2]
        out = np.concatenate([np.maximum(0, x0 - x) + np.maximum(0, x - x1), np.maximum(0, y0 - y) + np.maximum(0, y - y1),
                              np.maximum(0, -z)], 1)
        r = np.concatenate([r, box_w * out], 1)
    else:
        r = np.concatenate([r, 100.0 * np.maximum(0, -X[..., 2])], 1)
    return _huber(r)


def _huber(r, c=6.0):
    a = np.abs(r)
    return np.where(a <= c, r, np.sign(r) * np.sqrt(np.maximum(c * (2 * a - c), 0.0)))


def fit(cam: Camera, steps: np.ndarray, fps: float, uv: np.ndarray, inits: list[np.ndarray], box=None,
        box_w: float = 40.0, iters: int | None = None) -> tuple[np.ndarray, float]:
    """Levenberg-Marquardt over (p0, v0), all starts in lockstep (one batched simulation per
    Jacobian and one per trial step); returns (best theta, rms px of its image fit)."""
    iters = ITERS if iters is None else iters
    th = np.asarray(inits, dtype=np.float64).reshape(-1, 6).copy()
    S = len(th)
    lam = np.full(S, 1e-2)
    r = _residuals(th, cam, steps, fps, uv, box, box_w)
    c = (r * r).sum(1)
    active = np.ones(S, bool)
    for _ in range(iters):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        eps = 1e-4 * np.maximum(1.0, np.abs(th[idx]))  # (A, 6)
        batch = (th[idx][:, None, :] + eps[:, :, None] * np.eye(6)[None]).reshape(-1, 6)
        Rj = _residuals(batch, cam, steps, fps, uv, box, box_w).reshape(len(idx), 6, -1)
        trial = th[idx].copy()
        for a, i in enumerate(idx):
            J = ((Rj[a] - r[i]) / eps[a][:, None]).T
            A, g = J.T @ J, J.T @ r[i]
            try:
                trial[a] = th[i] - np.linalg.solve(A + lam[i] * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                trial[a] = th[i]
        nr = _residuals(trial, cam, steps, fps, uv, box, box_w)
        nc = (nr * nr).sum(1)
        for a, i in enumerate(idx):
            if nc[a] < c[i]:
                rel = (c[i] - nc[a]) / max(c[i], 1e-9)
                th[i], r[i], c[i], lam[i] = trial[a], nr[a], nc[a], max(lam[i] / 3, 1e-7)
                if rel < 1e-4:
                    active[i] = False
            else:
                lam[i] *= 10
                if lam[i] > 1e6:
                    active[i] = False
    best = int(np.argmin(c))
    X = simulate(th[best], steps, fps)[0]
    e = np.linalg.norm(cam.project(X) - uv, axis=1)
    return th[best], float(np.sqrt(np.mean(np.minimum(np.nan_to_num(e, nan=200.0), 200.0) ** 2)))


def _inits(cam: Camera, times: np.ndarray, uv: np.ndarray) -> list[np.ndarray]:
    """Start points: the first image point at several depths (heights 0.5-5 m above the
    floor, along its ray); velocity from the next points at the same depth."""
    r0 = cam.ray(uv[0])
    j = min(len(uv) - 1, 4)
    rj = cam.ray(uv[j])
    times = np.asarray(times, dtype=float)
    out = []
    for d in np.geomspace(2.0, 45.0, N_DEPTHS):
        p0 = cam.C + d * r0
        if not (-1.0 < p0[2] < 7.0):
            continue
        pj = cam.C + d * rj
        v0 = (pj - p0) / max(times[j], 1e-3)
        out.append(np.concatenate([p0, v0]))
    if not out:
        out.append(np.concatenate([cam.C + 10 * r0, np.zeros(3)]))
    return out


class FlightGeometry:
    """Per-flight 3D features for one calibration segment."""

    def __init__(self, img_to_court, width: int, height: int, fps: float):
        cam = Camera.from_homography(img_to_court, width, height)
        self.cam = cam.refine(img_to_court, width, height) if cam is not None else None
        self.fps = float(fps)
        self.box = ((-MARGIN_X, COURT_W + MARGIN_X), (-MARGIN_Y, COURT_L + MARGIN_Y))

    def __bool__(self) -> bool:
        return self.cam is not None

    def flight(self, frames: Sequence[int], xy: Sequence[Sequence[float]]) -> dict | None:
        if self.cam is None or len(frames) < MIN_POINTS:
            return None
        steps = np.asarray(frames, int) - int(frames[0])
        times = steps / self.fps
        uv = np.asarray(xy, float)
        inits = _inits(self.cam, times, uv)
        th, rms = fit(self.cam, steps, self.fps, uv, inits)
        X = simulate(th, steps, self.fps)[0]
        (x0, x1), (y0, y1) = self.box
        inside = float(np.mean((X[:, 0] >= x0) & (X[:, 0] <= x1) & (X[:, 1] >= y0) & (X[:, 1] <= y1)))
        cx = float(np.median(X[:, 0]))
        # Forced over our court: start from the free fit and from inits pulled inside.
        clip = [np.concatenate([np.clip(i[:3], [x0, y0, 0.0], [x1, y1, 6.0]), i[3:]]) for i in [th, *inits[::2]]]
        thb, rmsb = fit(self.cam, steps, self.fps, uv, clip, box=self.box)
        return {
            "rms": rms, "rms_box": rmsb, "inside": inside, "cx": cx,
            "off_x": max(0.0, x0 - cx, cx - x1), "speed0": float(np.linalg.norm(th[3:])),
            "zmin": float(X[:, 2].min()), "zmax": float(X[:, 2].max()), "n": len(frames),
        }


MAX_CAMERA_FIT_PX = 80.0  # a homography this far from any pinhole is not trusted in 3D


def geometry_for(calibration, width: int, height: int, fps: float):
    """``frame -> FlightGeometry | None`` over the calibration's segments (built lazily, one per
    segment). ``None`` when there is no calibration."""
    if calibration is None or not getattr(calibration, "segments", None):
        return None
    cache: dict[int, FlightGeometry | None] = {}

    def get(frame: int) -> FlightGeometry | None:
        seg = calibration.segment_for(frame)
        if seg is None or seg.homography is None:
            return None
        key = seg.start_frame
        if key not in cache:
            try:
                g = FlightGeometry(seg.homography, width, height, fps)
            except (np.linalg.LinAlgError, ValueError):
                g = None
            if g is not None and (g.cam is None or getattr(g.cam, "fit_px", 0.0) > MAX_CAMERA_FIT_PX):
                g = None
            cache[key] = g
        return cache[key]

    return get
