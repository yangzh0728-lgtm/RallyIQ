"""Simulate effect of lens distortion on court homography for RallyIQ-like setups.

Usage: python3 -I sim_lens.py <lens_profiles_repo_dir>
Uses Gyroflow lens profiles (CC0) as ground-truth distortion (OpenCV fisheye / Kannala-Brandt model).
"""
import json, sys, os
import numpy as np
import cv2
from scipy.optimize import least_squares

REPO = sys.argv[1]
rng = np.random.default_rng(0)

# ---------------- court model (BWF, metres). x across (-3.05..3.05), y along (0..13.4), z up
XS = [-3.05, -2.59, 2.59, 3.05]
YS = [0.0, 0.76, 4.72, 8.68, 12.64, 13.4]
LINES = []  # (p0, p1) segments on plane z=0
for x in XS:
    LINES.append(((x, 0.0), (x, 13.4)))
LINES.append(((0.0, 0.0), (0.0, 4.72)))
LINES.append(((0.0, 8.68), (0.0, 13.4)))
for y in YS:
    LINES.append(((-3.05, y), (3.05, y)))
KP = [(x, y) for x in XS for y in YS] + [(0.0, y) for y in YS]
KP = np.array(KP, float)
CORNERS = np.array([(-3.05, 0.0), (3.05, 0.0), (3.05, 13.4), (-3.05, 13.4)])


def sample_lines(step=0.10):
    pts, lid = [], []
    for i, (a, b) in enumerate(LINES):
        a, b = np.array(a), np.array(b)
        n = int(np.linalg.norm(b - a) / step)
        for t in np.linspace(0.02, 0.98, n):
            pts.append(a + t * (b - a)); lid.append(i)
    return np.array(pts), np.array(lid)

LS_PTS, LS_ID = sample_lines()
# eval grid: 0.25 m grid covering the court plus 0.3 m margin
gx, gy = np.meshgrid(np.arange(-3.35, 3.36, 0.25), np.arange(-0.3, 13.71, 0.25))
GRID = np.stack([gx.ravel(), gy.ravel()], 1)


def load_profile(rel, out_w):
    d = json.load(open(os.path.join(REPO, rel)))
    fp = d['fisheye_params']
    K = np.array(fp['camera_matrix'], float)
    D = np.array(fp['distortion_coeffs'], float)
    s = out_w / d['calib_dimension']['w']
    K[:2] *= s
    W = out_w; H = int(round(d['calib_dimension']['h'] * s))
    return K, D, W, H


def look_at(C, T):
    C, T = np.array(C, float), np.array(T, float)
    z = T - C; z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    x = np.cross(z, up); x /= np.linalg.norm(x)   # image x to the right
    y = np.cross(z, x)                             # image y down
    R = np.stack([x, y, z])                        # world->cam
    t = -R @ C
    return R, t


def project(P2, R, t, K, D):
    P3 = np.c_[P2, np.zeros(len(P2))]
    rvec, _ = cv2.Rodrigues(R)
    uv, _ = cv2.fisheye.projectPoints(P3.reshape(-1, 1, 3), rvec, t.reshape(3, 1), K, D)
    return uv.reshape(-1, 2)


def cam_depth(P2, R, t):
    P3 = np.c_[P2, np.zeros(len(P2))]
    return (P3 @ R.T + t)[:, 2]


def kb_unproj_norm(uv, K, D):
    """distorted pixels -> undistorted normalized pinhole coords (Kannala-Brandt / OpenCV fisheye), Newton."""
    xd = (uv - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    td = np.linalg.norm(xd, axis=1)
    # monotonic range of theta_d(theta), then bisection (robust for strongly distorted / folded profiles)
    tg = np.linspace(1e-4, np.pi / 2 - 1e-3, 3000); g2 = tg * tg
    dg = 1 + 3*D[0]*g2 + 5*D[1]*g2**2 + 7*D[2]*g2**3 + 9*D[3]*g2**4
    thmax = tg[np.argmax(dg <= 0)] if (dg <= 0).any() else tg[-1]
    lo = np.zeros_like(td); hi = np.full_like(td, thmax)
    for _ in range(60):
        mid = 0.5 * (lo + hi); m2 = mid * mid
        val = mid * (1 + D[0]*m2 + D[1]*m2**2 + D[2]*m2**3 + D[3]*m2**4) - td
        lo = np.where(val < 0, mid, lo); hi = np.where(val >= 0, mid, hi)
    th = 0.5 * (lo + hi)
    th = np.clip(th, 0, np.pi/2 - 1e-3)
    scale = np.where(td > 1e-12, np.tan(th) / np.maximum(td, 1e-12), 1.0)
    return xd * scale[:, None]


def undist(uv, K, D):
    return kb_unproj_norm(uv, K, D) * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]


def apply_H(Hm, p):
    q = np.c_[p, np.ones(len(p))] @ Hm.T
    return q[:, :2] / q[:, 2:3]


def fit_H(src, dst):
    Hm, _ = cv2.findHomography(src, dst, 0)
    return Hm


def errs_cm(est, gt):
    return np.linalg.norm(est - gt, axis=1) * 100


# --------- self-calibration 1: 1-parameter division model + homography (minimal change to current pipeline)
def div_undist(uv, lam, c, s):
    d = (uv - c) / s
    r2 = (d ** 2).sum(1, keepdims=True)
    return c + d * s / (1 + lam * r2)


def closest_on_lines(P):
    out = np.empty_like(P)
    for i, (a, b) in enumerate(LINES):
        m = LS_ID == i
        a, b = np.array(a), np.array(b)
        dvec = (b - a) / np.linalg.norm(b - a)
        out[m] = a + ((P[m] - a) @ dvec)[:, None] * dvec
    return out


def fit_division(kp_obs, ls_obs, W, H, Himg2court, fix_lam=False):
    c = np.array([W / 2, H / 2]); s = float(max(W, H))

    def f(p):
        if fix_lam:
            p = np.r_[0.0, p]
        lam = p[0]; G = np.r_[p[1:], 1.0].reshape(3, 3)   # court->undistorted image
        ku = div_undist(kp_obs, lam, c, s); lu = div_undist(ls_obs, lam, c, s)
        rk = apply_H(G, KP) - ku
        Pl = apply_H(np.linalg.inv(G), lu)
        rl = apply_H(G, closest_on_lines(Pl)) - lu
        return np.r_[rk.ravel(), rl.ravel()]
    G0 = np.linalg.inv(Himg2court); G0 /= G0[2, 2]
    p0 = G0.ravel()[:8] if fix_lam else np.r_[0.0, G0.ravel()[:8]]
    r = least_squares(f, p0, method='lm', x_scale='jac', max_nfev=5000)
    x = np.r_[0.0, r.x] if fix_lam else r.x
    lam = x[0]; G = np.r_[x[1:], 1.0].reshape(3, 3); Gi = np.linalg.inv(G)
    return (lambda uv: apply_H(Gi, div_undist(uv, lam, c, s))), lam


# --------- self-calibration 2: full camera model (f, k1,k2 KB, R, t) with the court as calibration target
def fit_kb(kp_obs, ls_obs, W, H, f0, k0=(0.0, 0.0), nk=2):
    cx, cy = W / 2, H / 2
    Kc = lambda f: np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    D0 = np.r_[np.array(k0[:nk]), np.zeros(4 - nk)]
    # pose init: PnP on keypoints undistorted with the initial guess
    n0 = kb_unproj_norm(kp_obs, Kc(f0), D0)
    ok, rv0, t0 = cv2.solvePnP(np.c_[KP, np.zeros(len(KP))], n0, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)

    def unpack(p):
        f = p[0]; k = np.zeros(4); k[:nk] = p[1:1 + nk]
        return Kc(f), k, p[1 + nk:4 + nk], p[4 + nk:7 + nk]

    def backproj(uv, K, k, rv, t):
        R, _ = cv2.Rodrigues(rv)
        n = kb_unproj_norm(uv, K, k)
        rays = np.c_[n, np.ones(len(n))] @ R
        C = -R.T @ t
        lam = -C[2] / rays[:, 2]
        return C[:2] + lam[:, None] * rays[:, :2]

    def proj(P2, K, k, rv, t):
        uv, _ = cv2.fisheye.projectPoints(np.c_[P2, np.zeros(len(P2))].reshape(-1, 1, 3), rv, t.reshape(3, 1), K, k)
        return uv.reshape(-1, 2)

    def f(p):
        K, k, rv, t = unpack(p)
        rk = proj(KP, K, k, rv, t) - kp_obs
        Pl = backproj(ls_obs, K, k, rv, t)
        rl = proj(closest_on_lines(Pl), K, k, rv, t) - ls_obs
        return np.r_[rk.ravel(), rl.ravel()]
    p0 = np.r_[f0, np.array(k0[:nk]), rv0.ravel(), t0.ravel()]
    r = least_squares(f, p0, method='trf', x_scale='jac', max_nfev=3000)
    K, k, rv, t = unpack(r.x)
    return (lambda uv: backproj(uv, K, k, rv, t)), K, k


def run(name, prof, C, T, out_w=1920, sigma=1.0, nmc=1, wrong_prof=None, f_err=0.03, n_selfcal=20):
    K, D, W, H = load_profile(prof, out_w)
    R, t = look_at(C, T)
    allp = np.r_[KP, LS_PTS]
    assert (cam_depth(allp, R, t) > 0.2).all()
    uv_kp = project(KP, R, t, K, D); uv_ls = project(LS_PTS, R, t, K, D); uv_g = project(GRID, R, t, K, D)
    inside = lambda u: (u[:, 0] > 0) & (u[:, 0] < W) & (u[:, 1] > 0) & (u[:, 1] < H)
    assert inside(uv_kp).all(), 'keypoint outside image'
    lsv = inside(uv_ls)
    Pg3 = np.c_[GRID, np.zeros(len(GRID))] @ R.T + t
    ang = np.degrees(np.arccos(Pg3[:, 2] / np.linalg.norm(Pg3, axis=1)))
    th = np.linspace(1e-3, np.pi / 2 - 1e-3, 2000); t2 = th * th
    dth = 1 + 3*D[0]*t2 + 5*D[1]*t2**2 + 7*D[2]*t2**3 + 9*D[3]*t2**4
    th_max = np.degrees(th[np.argmax(dth <= 0)]) if (dth <= 0).any() else 89.9
    gmask = inside(uv_g) & (ang < min(80, 0.95 * th_max))
    Pk3 = np.c_[KP, np.zeros(len(KP))] @ R.T + t
    pin = (Pk3[:, :2] / Pk3[:, 2:3]) * K[0, 0] + K[:2, 2]
    disp = np.linalg.norm(pin - uv_kp, axis=1)
    ci = [int(np.argmin(np.linalg.norm(KP - c, axis=1))) for c in CORNERS]
    gd = np.min(np.linalg.norm(GRID[:, None] - CORNERS[None], axis=2), axis=1)
    near_corner = (gd < 1.0) & gmask
    out = {'th_valid_deg': float(th_max), 'grid_pts_eval': int(gmask.sum()), 'grid_pts_inside_img': int(inside(uv_g).sum()), 'name': name, 'sigma_px': sigma, 'nmc': nmc, 'W': W, 'H': H, 'line_samples_visible': float(lsv.mean()),
           'f_px': float(K[0, 0]), 'D': [float(x) for x in D],
           'corner_disp_px': [round(float(disp[i]), 1) for i in ci], 'kp_disp_px_max': float(disp.max())}
    global LS_ID
    LS_ID_full = LS_ID
    M = {}
    add = lambda k, kpe, ge: M.setdefault(k, []).append((kpe, ge))
    fits = []
    for it in range(nmc):
        kp_o = uv_kp + rng.normal(0, sigma, uv_kp.shape)
        ls_o = (uv_ls + rng.normal(0, sigma, uv_ls.shape))[lsv]
        cn = uv_kp[ci] + rng.normal(0, 2 * sigma, (4, 2))
        HA = cv2.getPerspectiveTransform(cn.astype(np.float32), CORNERS.astype(np.float32))
        add('A_4corner_noundist', errs_cm(apply_H(HA, uv_kp), KP), errs_cm(apply_H(HA, uv_g), GRID))
        HB = fit_H(kp_o, KP)
        add('B_LS30_noundist', errs_cm(apply_H(HB, uv_kp), KP), errs_cm(apply_H(HB, uv_g), GRID))
        HC = fit_H(undist(kp_o, K, D), KP)
        add('C_undist_trueprofile', errs_cm(apply_H(HC, undist(uv_kp, K, D)), KP), errs_cm(apply_H(HC, undist(uv_g, K, D)), GRID))
        if it < n_selfcal:
            LS_ID = LS_ID_full[lsv]
            try:
                fC2, _ = fit_division(undist(kp_o, K, D), undist(ls_o, K, D), W, H, HC, fix_lam=True)
                add('C2_undist_trueprofile+H_from_lines', errs_cm(fC2(undist(uv_kp, K, D)), KP), errs_cm(fC2(undist(uv_g, K, D)), GRID))
            finally:
                LS_ID = LS_ID_full
        cnu = undist(cn, K, D)
        HC4 = cv2.getPerspectiveTransform(cnu.astype(np.float32), CORNERS.astype(np.float32))
        add('C4_undist_trueprofile_4corner', errs_cm(apply_H(HC4, undist(uv_kp, K, D)), KP), errs_cm(apply_H(HC4, undist(uv_g, K, D)), GRID))
        if wrong_prof:
            K2, D2, _, _ = load_profile(wrong_prof, out_w)
            HD = fit_H(undist(kp_o, K2, D2), KP)
            add('D1_undist_wrongmode', errs_cm(apply_H(HD, undist(uv_kp, K2, D2)), KP), errs_cm(apply_H(HD, undist(uv_g, K2, D2)), GRID))
        K3 = K.copy(); K3[0, 0] *= 1 + f_err; K3[1, 1] *= 1 + f_err
        HD = fit_H(undist(kp_o, K3, D), KP)
        add('D2_undist_f+%d%%' % round(100 * f_err), errs_cm(apply_H(HD, undist(uv_kp, K3, D)), KP), errs_cm(apply_H(HD, undist(uv_g, K3, D)), GRID))
        if it < n_selfcal:
            LS_ID = LS_ID_full[lsv]
            try:
                fE, lam = fit_division(kp_o, ls_o, W, H, HB)
                add('E_selfcal_div1+H', errs_cm(fE(uv_kp), KP), errs_cm(fE(uv_g), GRID))
                fF, KF, kF = fit_kb(kp_o, ls_o, W, H, K[0, 0] * 1.10, k0=(0.0, 0.0), nk=2)
                fits.append((float(KF[0, 0] / K[0, 0] - 1), float(kF[0]), float(kF[1])))
                add('F_selfcal_KB2+f+pose', errs_cm(fF(uv_kp), KP), errs_cm(fF(uv_g), GRID))
            finally:
                LS_ID = LS_ID_full
    for k, v in M.items():
        kpe = np.array([a for a, b in v]); ge = np.array([b for a, b in v])
        out[k] = {
            'corner_cm_each(mean)': [round(float(x), 1) for x in kpe[:, ci].mean(0)],
            'kp30_cm_mean': round(float(kpe.mean()), 1), 'kp30_cm_max': round(float(kpe.max(1).mean()), 1),
            'grid_cm_mean': round(float(ge[:, gmask].mean()), 1),
            'grid_1m_of_corners_cm_mean': round(float(ge[:, near_corner].mean()), 1),
            'grid_1m_of_corners_cm_p95': round(float(np.percentile(ge[:, near_corner], 95)), 1),
        }
    if fits:
        fa = np.array(fits)
        out['F_fit_f_relerr_median'] = float(np.median(np.abs(fa[:, 0])))
        out['F_fit_k_median'] = [float(x) for x in np.median(fa[:, 1:], 0)]
    return out


if __name__ == '__main__':
    DJI = 'DJI/DJI_Action 3_FOV 155 f2.8__4k_16by9_3840x2160-59.94fps.json'
    DJI_OTHER = 'DJI/DJI_Osmo Action 3_FOV_ 145 f2.8_C_4k_16by9_3840x2160-50.00fps.json'
    GOPRO = 'GoPro/GoPro_HERO10 Black_Wide_16by9.json'
    IP05 = 'Mobile phones/Apple/Apple_iPhone 13 Pro Max_0.5 Wide__4k_16by9_3840x2160-24.00fps - Leon Pearce.json'
    IP1 = 'Mobile phones/Apple/Apple_iPhone 15 Pro Max_24mm__4k_16by9_3840x2160-59.92fps.json'
    setups = [
        ('DJI Action3 155deg, behind baseline 2.0m, h=1.2m', DJI, (0, -2.0, 1.2), (0, 6.0, 0), DJI_OTHER, 0.03),
        ('DJI Action3 155deg, behind baseline 3.0m, h=1.2m', DJI, (0, -3.0, 1.2), (0, 6.5, 0), DJI_OTHER, 0.03),
        ('DJI Action3 155deg, behind baseline 4.0m, h=1.5m', DJI, (0, -4.0, 1.5), (0, 7.0, 0), DJI_OTHER, 0.03),
        ('DJI Action3 155deg, side view 4.0m from sideline at net line, h=1.2m', DJI, (-7.05, 6.7, 1.2), (0.0, 6.7, 0), DJI_OTHER, 0.03),
        ('GoPro HERO10 Wide, behind baseline 2.0m, h=1.2m', GOPRO, (0, -2.0, 1.2), (0, 6.0, 0), None, 0.03),
        ('iPhone 13 Pro Max 0.5x, behind baseline 3.5m, h=1.3m', IP05, (0, -3.5, 1.3), (0, 6.5, 0), None, 0.03),
        ('iPhone 15 Pro Max 1x 24mm, behind baseline 6.0m, h=1.5m', IP1, (0, -6.0, 1.5), (0, 6.7, 0), None, 0.03),
    ]
    res = []
    for name, prof, C, T, wrong, ferr in setups:
        try:
            r0 = run(name, prof, C, T, sigma=0.0, nmc=1, wrong_prof=wrong, f_err=ferr, n_selfcal=1)
            r1 = run(name, prof, C, T, sigma=1.0, nmc=int(os.environ.get('NMC', '100')), wrong_prof=wrong, f_err=ferr,
                     n_selfcal=int(os.environ.get('NSC', '20')))
        except AssertionError as e:
            r0 = r1 = {'name': name, 'error': str(e)}
        res.append({'noise_free': r0, 'noisy_1px': r1})
        print(json.dumps(res[-1], indent=1), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sim_results.json'), 'w'), indent=1)
