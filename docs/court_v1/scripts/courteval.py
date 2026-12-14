"""Court-homography metrics vs hidden GT (1920x1080).
court_err_m: mean distance (m) between GT and predicted court positions of visible floor grid points inside the GT court
(1 m grid incl. lines); corner_err_px: mean px distance of the 4 doubles corners when inside an enlarged frame."""
import json, os
import numpy as np

GT = "/Volumes/T7/RallyIQ_training/court_v1/gt_hidden"
FR = "/Volumes/T7/RallyIQ_training/court_v1/frames"
CORNERS = np.array([(0, 0), (6.1, 0), (6.1, 13.4), (0, 13.4)], float)
GX, GY = np.meshgrid(np.linspace(0, 6.1, 7), np.linspace(0, 13.4, 15))
GRID = np.c_[GX.ravel(), GY.ravel()]


def proj(H, p):
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def gt(key):
    p = f"{GT}/{key}.json"
    return np.array(json.load(open(p))["image_from_court"]) if os.path.exists(p) else None


def errors(H_pred, H_gt, size=(1920, 1080)):
    if H_pred is None:
        return {"court_err_m": None, "corner_err_px": None}
    w, h = size
    q, z = proj(H_gt, GRID)
    vis = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    out = {}
    if vis.sum() >= 3:
        Hi = np.linalg.inv(np.asarray(H_pred, float))
        c, zc = proj(Hi, q[vis])
        d = np.linalg.norm(c - GRID[vis], axis=1)
        d[~np.isfinite(d) | (zc <= 0)] = 99.0
        out["court_err_m"] = float(np.mean(np.minimum(d, 99.0)))
    else:
        out["court_err_m"] = None
    a, za = proj(H_gt, CORNERS)
    b, zb = proj(H_pred, CORNERS)
    ins = (za > 0) & (a[:, 0] > -200) & (a[:, 0] < w + 200) & (a[:, 1] > -200) & (a[:, 1] < h + 200)
    out["corner_err_px"] = float(np.mean(np.linalg.norm(a[ins] - b[ins], axis=1))) if ins.any() and (zb[ins] > 0).all() else None
    return out
