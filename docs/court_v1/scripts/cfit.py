"""Claude-guided court fit: rough correspondences -> line-snapped homography -> overlays for checking.

Court frame (project convention): x across 0..6.1, y along 0..13.4, y=0 near baseline, net at 6.7.
All pixel coordinates are in the 1920-wide working frames (frames/<key>/*.jpg).

usage:
  cfit.py grid KEY [IMG]                 -> grid.jpg (coordinate grid on median, for reading points)
  cfit.py crop KEY x0 y0 x1 y1 [IMG]     -> crop.jpg (2x zoom with grid)
  cfit.py fit KEY spec.json              -> fit.json + overlays
     spec.json: {"pairs": [[cx, cy, px, py], ...], "mask": "white"|"blue"|"any", "snap": true,
                 "img": "median.jpg"}
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = "/Volumes/T7/RallyIQ_training/court_v1/frames"
W, L = 6.10, 13.40
TY = [0.0, 0.76, 6.7 - 1.98, 6.7 + 1.98, L - 0.76, L]
LX = [0.0, 0.46, 3.05, W - 0.46, W]


def segments():
    segs = [((0, y), (W, y)) for y in TY]
    for x in LX:
        if abs(x - 3.05) < 1e-6:
            segs += [((x, 0), (x, TY[2])), ((x, TY[3]), (x, L))]
        else:
            segs.append(((x, 0), (x, L)))
    return segs


def samples(step=0.05):
    pts, seg_id = [], []
    for i, (a, b) in enumerate(segments()):
        a, b = np.array(a, float), np.array(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        pts.append(a + t * (b - a))
        seg_id += [i] * n
    return np.concatenate(pts), np.array(seg_id)


def proj(H, p):
    p = np.asarray(p, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def line_mask(img, mode="white"):
    """Thin bright (or coloured) line pixels -> uint8 0/255."""
    h, w = img.shape[:2]
    k = max(9, int(round(w / 1920 * 17)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if mode == "blue":
        # blue/dark tape on a yellow wood floor: dip in Lab b*
        chan = 255 - cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 2]
    elif mode == "any":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        chan = cv2.max(hsv[..., 2], hsv[..., 1])
    else:
        chan = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(chan, cv2.MORPH_TOPHAT, se)
    thr = max(12.0 if mode != "blue" else 5.0, float(np.percentile(th, 93)))
    m = (th >= thr).astype(np.uint8) * 255
    return m, th


def grid(img, step=100, scale=1.0, origin=(0, 0)):
    out = img.copy()
    h, w = out.shape[:2]
    ox, oy = origin
    s = step
    x0 = (int(np.ceil(ox / s)) * s)
    for X in range(x0, int(ox + w / scale) + 1, s):
        x = int(round((X - ox) * scale))
        cv2.line(out, (x, 0), (x, h), (0, 255, 255) if X % (5 * s) == 0 else (0, 160, 160), 1)
        cv2.putText(out, str(X), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    y0 = (int(np.ceil(oy / s)) * s)
    for Y in range(y0, int(oy + h / scale) + 1, s):
        y = int(round((Y - oy) * scale))
        cv2.line(out, (0, y), (w, y), (0, 255, 255) if Y % (5 * s) == 0 else (0, 160, 160), 1)
        cv2.putText(out, str(Y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


def draw_court(img, H, color=(0, 0, 255), thick=1, labels=True):
    out = img.copy()
    for a, b in segments():
        p = np.linspace(a, b, 60)
        q, z = proj(H, p)
        q = q[(z > 0) & np.isfinite(q).all(1) & (np.abs(q) < 1e5).all(1)]
        if len(q) < 2:
            continue
        cv2.polylines(out, [np.round(q).astype(np.int32)], False, color, thick, cv2.LINE_AA)
    # net posts
    for x in (0.0, W):
        (px, py), = proj(H, [(x, 6.7)])[0]
        if not (np.isfinite(px) and abs(px) < 1e5 and abs(py) < 1e5):
            continue
        cv2.circle(out, (int(px), int(py)), 5, (255, 0, 255), 2)
    if labels:
        for name, xy in [("NL", (0, 0)), ("NR", (W, 0)), ("FR", (W, L)), ("FL", (0, L))]:
            (px, py), = proj(H, [xy])[0]
            if not (np.isfinite(px) and np.isfinite(py) and abs(px) < 1e5 and abs(py) < 1e5):
                continue
            cv2.putText(out, name, (int(px) + 4, int(py) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return out


def support(H, dist, tol=3.0):
    """Per-segment share of visible samples within tol px of a line pixel."""
    pts, sid = samples(0.05)
    q, z = proj(H, pts)
    h, w = dist.shape
    vis = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
    d = np.full(len(q), np.inf)
    qi = np.round(q[vis]).astype(int)
    d[vis] = dist[qi[:, 1], qi[:, 0]]
    out = {}
    names = [f"T{y:.2f}" for y in TY] + [f"L{x:.2f}" + s for x in LX for s in (["n", "f"] if abs(x - 3.05) < 1e-6 else [""])]
    for i in range(sid.max() + 1):
        sel = (sid == i) & vis
        out[names[i]] = (round(float(np.mean(d[sel] <= tol)), 2) if sel.sum() > 5 else None, int(sel.sum()))
    tot = vis.sum()
    return out, float(np.mean(d[vis] <= tol)) if tot else 0.0, float(tot) / len(q)


def H_from4(src, dst):
    return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)).astype(float)


def refine(H0, dist, trunc_seq=(10, 5, 3), max_move=(20, 10, 5)):
    """Chamfer refinement. Parameters are the image positions of 4 court anchor points
    (moved at most max_move px per stage), so the homography cannot degenerate."""
    pts, _ = samples(0.1)
    h, w = dist.shape
    distf = dist.astype(np.float32)
    anchors = np.array([(0.46, 0.76), (5.64, 0.76), (5.64, 6.7), (0.46, 6.7)], float)
    # use anchors that are in view if possible: fall back to near-court ones
    def look(q):
        x = np.clip(q[:, 0], 0, w - 1.001)
        y = np.clip(q[:, 1], 0, h - 1.001)
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = x - x0, y - y0
        return (distf[y0, x0] * (1 - fx) * (1 - fy) + distf[y0, x0 + 1] * fx * (1 - fy)
                + distf[y0 + 1, x0] * (1 - fx) * fy + distf[y0 + 1, x0 + 1] * fx * fy)

    H = H0 / H0[2, 2]
    for T, M in zip(trunc_seq, max_move):
        a0, _ = proj(H, anchors)
        def res(p):
            Hp = H_from4(anchors, p.reshape(4, 2))
            q, z = proj(Hp, pts)
            ok = np.isfinite(q).all(1)
            vis = ok & (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
            qq = np.where(ok[:, None], q, 0)
            return np.where(vis, np.minimum(look(qq), T), T * 0.5)
        x0 = a0.ravel()
        r = least_squares(res, x0, bounds=(x0 - M, x0 + M), diff_step=1e-3, max_nfev=300)
        H = H_from4(anchors, r.x.reshape(4, 2))
        H = H / H[2, 2]
    return H


def dlt(src_h, dst_h):
    """Homography from homogeneous point pairs (N>=4), src court -> dst image."""
    A = []
    for (X, Y, Z), (x, y, z) in zip(src_h, dst_h):
        p = np.array([X, Y, Z], float)
        A.append(np.r_[np.zeros(3), -z * p, y * p])
        A.append(np.r_[z * p, np.zeros(3), -x * p])
    A = np.array(A)
    # normalise rows
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def court_line(spec):
    """'x=3.05' or 'y=0' -> homogeneous line a*x+b*y+c=0."""
    k, v = spec.split("=")
    v = float(v)
    return np.array([1.0, 0, -v]) if k.strip() == "x" else np.array([0, 1.0, -v])


def correspondences(spec):
    src, dst = [], []
    for cx, cy, px, py in spec.get("pairs", []):
        src.append([cx, cy, 1.0]); dst.append([px, py, 1.0])
    lines = spec.get("lines", [])
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            c = np.cross(court_line(lines[i]["court"]), court_line(lines[j]["court"]))
            if np.allclose(c, 0):
                continue
            (a1, a2), (b1, b2) = lines[i]["img"], lines[j]["img"]
            l1 = np.cross([*a1, 1.0], [*a2, 1.0]); l2 = np.cross([*b1, 1.0], [*b2, 1.0])
            d = np.cross(l1, l2)
            src.append(list(c / np.abs(c).max())); dst.append(list(d / np.abs(d).max()))
    return np.array(src), np.array(dst)


def load(key, name="median.jpg"):
    p = os.path.join(ROOT, key, name)
    im = cv2.imread(p)
    if im is None:
        raise SystemExit(f"no image {p}")
    return im


def main():
    cmd, key = sys.argv[1], sys.argv[2]
    d = os.path.join(ROOT, key)
    if cmd == "grid":
        im = load(key, sys.argv[3] if len(sys.argv) > 3 else "median.jpg")
        cv2.imwrite(os.path.join(d, "grid.jpg"), grid(im), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif cmd == "crop":
        x0, y0, x1, y1 = map(int, sys.argv[3:7])
        im = load(key, sys.argv[7] if len(sys.argv) > 7 else "median.jpg")
        c = im[max(0, y0):y1, max(0, x0):x1]
        s = min(3.0, 1800 / max(1, c.shape[1]), 1000 / max(1, c.shape[0]))
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        step = 50 if (x1 - x0) > 300 else 20
        cv2.imwrite(os.path.join(d, "crop.jpg"), grid(c, step, s, (max(0, x0), max(0, y0))), [cv2.IMWRITE_JPEG_QUALITY, 92])
    elif cmd == "fit":
        spec = json.load(open(sys.argv[3]))
        im = load(key, spec.get("img", "median.jpg"))
        pr = np.array(spec.get("pairs", []), float).reshape(-1, 4)
        src_h, dst_h = correspondences(spec)
        H0 = dlt(src_h, dst_h)
        m, _ = line_mask(im, spec.get("mask", "white"))
        cv2.imwrite(os.path.join(d, "mask.png"), m)
        dist = cv2.distanceTransform(255 - m, cv2.DIST_L2, 3)
        H = refine(H0, dist) if spec.get("snap", True) else H0
        sup0 = support(H0, dist)
        sup = support(H, dist)
        q0, _ = proj(H, pr[:, :2])
        click_res = np.linalg.norm(q0 - pr[:, 2:4], axis=1)
        res = {"key": key, "image_size": [im.shape[1], im.shape[0]], "image_from_court": H.tolist(),
               "init_from_court": H0.tolist(), "support_init": sup0[1], "support": sup[1],
               "visible_share": sup[2], "per_line": sup[0], "pair_residual_px": click_res.round(1).tolist()}
        json.dump(res, open(os.path.join(d, "fit.json"), "w"), indent=1)
        ov = draw_court(im, H)
        ov = draw_court(ov, H0, (0, 255, 0), 1, False) if spec.get("show_init") else ov
        cv2.imwrite(os.path.join(d, "fit_overlay.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(json.dumps({k: res[k] for k in ("support_init", "support", "visible_share", "pair_residual_px")}))
        print(json.dumps(res["per_line"]))
    elif cmd == "check":
        # overlay fit on several raw frames -> contact sheet
        H = np.array(json.load(open(os.path.join(d, sys.argv[3] if len(sys.argv) > 3 else "fit.json")))["image_from_court"])
        fs = sorted(f for f in os.listdir(d) if f.startswith("f") and f.endswith(".jpg"))
        sel = [fs[i] for i in np.linspace(0, len(fs) - 1, min(4, len(fs))).astype(int)]
        tiles = []
        for f in sel:
            im = cv2.imread(os.path.join(d, f))
            m, _ = line_mask(im, json.load(open(os.path.join(d, "fit.json"))).get("mask", "white") if False else "white")
            dist = cv2.distanceTransform(255 - m, cv2.DIST_L2, 3)
            s = support(H, dist)[1]
            t = draw_court(im, H, thick=2)
            cv2.putText(t, f"{f} sup={s:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3)
            tiles.append(cv2.resize(t, (960, 540)))
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
        cv2.imwrite(os.path.join(d, "check.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__" and sys.argv[1] not in ("look", "where", "sheet"):
    main()


def look(key, mode="blue"):
    im = load(key)
    if mode == "blue":
        ch = 255 - cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 2]
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        v = np.clip(cv2.morphologyEx(ch, cv2.MORPH_TOPHAT, se).astype(np.float32) * 8, 0, 255).astype(np.uint8)
    else:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        v = np.clip(cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se).astype(np.float32) * 4, 0, 255).astype(np.uint8)
    d = os.path.join(ROOT, key)
    cv2.imwrite(os.path.join(d, "grid.jpg"), grid(im), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(d, f"lines_{mode}.jpg"), grid(cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__" and sys.argv[1] == "look":
    look(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "blue")


def where(key, fitname, pts):
    H = np.array(json.load(open(os.path.join(ROOT, key, fitname)))["image_from_court"])
    q, _ = proj(np.linalg.inv(H), pts)
    return q


if __name__ == "__main__" and sys.argv[1] == "where":
    # cfit.py where KEY FIT.json x,y x,y ...   -> court metres of image points (e.g. player feet)
    P = [tuple(map(float, a.split(","))) for a in sys.argv[4:]]
    for p, c in zip(P, where(sys.argv[2], sys.argv[3], P)):
        print(f"img {p} -> court x={c[0]:.2f} y={c[1]:.2f}")


if __name__ == "__main__" and sys.argv[1] == "sheet":
    # cfit.py sheet KEY [FIT.json] -> sheet.jpg: 6 frames across the video (2x3, each 960x540, grid every 200 full-res px),
    # with the court drawn if a fit is given. Use it to see players and camera moves.
    key = sys.argv[2]
    d = os.path.join(ROOT, key)
    H = None
    if len(sys.argv) > 3:
        H = np.array(json.load(open(os.path.join(d, sys.argv[3])))["image_from_court"])
    fs = sorted(f for f in os.listdir(d) if f.startswith("f") and f.endswith(".jpg") and f[1:3].isdigit())
    sel = [fs[i] for i in np.linspace(0, len(fs) - 1, min(6, len(fs))).astype(int)]
    tiles = []
    for f in sel:
        im = cv2.imread(os.path.join(d, f))
        if H is not None:
            im = draw_court(im, H, thick=2)
        im = grid(im, 200)
        t = cv2.resize(im, (960, 540))
        cv2.putText(t, f, (10, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])
    cv2.imwrite(os.path.join(d, "sheet.jpg" if H is None else "sheet_fit.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
