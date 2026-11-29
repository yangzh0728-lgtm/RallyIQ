import sys, json, numpy as np, cv2
prof = json.load(open(sys.argv[1]))
fp = prof["fisheye_params"]; s = 1920/prof["calib_dimension"]["w"]
K = np.array(fp["camera_matrix"], float); K[:2] *= s
D = np.array(fp["distortion_coeffs"], float)
W, Hh = 1920, 1080
# court: X across (+-3.05), Y along (0 near baseline .. 13.40 far baseline)
xs = [-3.05, -2.59, 0.0, 2.59, 3.05]
ys_half = [0.0, 0.76, 6.70-1.98]
ys = ys_half + [13.40 - y for y in ys_half]
G = np.array([[x, y] for y in ys for x in xs])
assert len(G) == 30
corners_idx = [i for i, (x, y) in enumerate(G) if abs(x) == 3.05 and y in (0.0, 13.40)]
near_idx = [i for i in corners_idx if G[i, 1] == 0]; far_idx = [i for i in corners_idx if G[i, 1] == 13.40]

def cam(back, h, pitch_deg):
    p = np.radians(pitch_deg); c, sn = np.cos(p), np.sin(p)
    R = np.array([[1, 0, 0], [0, -sn, -c], [0, c, -sn]])
    C = np.array([0, -back, h])
    return R, C

def project(R, C, pts2, Kp=K, Dp=D):
    P = np.c_[pts2, np.zeros(len(pts2))]
    Pc = (R @ (P - C).T).T
    assert (Pc[:, 2] > 0).all()
    n = Pc[:, :2] / Pc[:, 2:3]
    pin = n @ Kp[:2, :2].T + Kp[:2, 2]
    dist = cv2.fisheye.distortPoints(n.reshape(-1, 1, 2).astype(np.float64), Kp, Dp).reshape(-1, 2)
    return pin, dist

def herr(Hm, img, gt):
    p = cv2.perspectiveTransform(img.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return np.linalg.norm(p - gt, axis=1) * 100  # cm

def inframe(pts): return (pts[:, 0] >= 0).all() and (pts[:, 0] < W).all() and (pts[:, 1] >= 0).all() and (pts[:, 1] < Hh).all()

def ls(img): return cv2.findHomography(img, G, 0)[0]
def c4(img, idx=corners_idx): return cv2.findHomography(img[idx], G[idx], 0)[0]

rng = np.random.default_rng(0)
print("K scaled", K.round(2).tolist(), "D", D)
configs = [(2.0, 1.2), (3.0, 1.2), (4.0, 1.5)]
for back, h in configs:
    a_near = np.degrees(np.arctan2(h, back)); a_far = np.degrees(np.arctan2(h, back + 13.4))
    mid = (a_near + a_far) / 2
    print(f"\n=== back {back} m, h {h} m; depression near-centre {a_near:.1f}, far {a_far:.1f}, mid {mid:.1f}")
    for pitch in [mid - 8, mid - 4, mid, mid + 4, mid + 8]:
        R, C = cam(back, h, pitch)
        pin, dist = project(R, C, G)
        ok = inframe(dist)
        disp = np.linalg.norm(pin - dist, axis=1)
        e_ls = herr(ls(dist), dist, G)
        e_4 = herr(c4(dist), dist, G)
        # pinhole sanity
        e_pin = herr(ls(pin), pin, G).max()
        print(f" pitch {pitch:5.1f} inframe={ok} y-range [{dist[:,1].min():.0f},{dist[:,1].max():.0f}] x-range [{dist[:,0].min():.0f},{dist[:,0].max():.0f}] "
              f"| near-corner disp {disp[near_idx].mean():.0f}px far {disp[far_idx].mean():.0f}px "
              f"| LS near {e_ls[near_idx].mean():.1f} far {e_ls[far_idx].mean():.1f} max {e_ls.max():.1f} "
              f"| 4c mean {e_4.mean():.1f} max {e_4.max():.1f} | pin {e_pin:.1e}")
        # (c) click noise on 4 corners
        for sig, lab in [(2.0, "sig2/axis"), (2/np.sqrt(2), "2pxRMSradial")]:
            fn, fn_pin, fall = [], [], []
            for t in range(2000):
                nz = rng.normal(0, sig, (4, 2))
                d = dist.copy(); d[corners_idx] += nz
                pn = pin.copy(); pn[corners_idx] += nz
                fn.append(herr(c4(d), dist, G)[far_idx].mean()); fall.append(herr(c4(d), dist, G).mean())
                fn_pin.append(herr(c4(pn), pin, G)[far_idx].mean())
            print(f"    noise {lab}: far-corner mean err (distorted) {np.mean(fn):.1f} cm, pinhole+noise only {np.mean(fn_pin):.1f} cm, distortion-only far {e_4[far_idx].mean():.1f}; all-30 mean w/ noise {np.mean(fall):.1f} (noise-free {e_4.mean():.1f})")
        # (d) undistort with true and with f+3%
        def und(Kp):
            u = cv2.fisheye.undistortPoints(dist.reshape(-1, 1, 2), Kp, D, P=Kp).reshape(-1, 2)
            return u
        u0 = und(K); e0 = herr(ls(u0), u0, G).max(); e04 = herr(c4(u0), u0, G).max()
        K3 = K.copy(); K3[0, 0] *= 1.03; K3[1, 1] *= 1.03
        u3 = und(K3); e3 = herr(ls(u3), u3, G).max(); e34 = herr(c4(u3), u3, G).max()
        K3m = K.copy(); K3m[0, 0] *= 0.97; K3m[1, 1] *= 0.97
        u3m = und(K3m); e3m = herr(ls(u3m), u3m, G).max(); e3m4 = herr(c4(u3m), u3m, G).max()
        print(f"    undist true: LS max {e0:.2e} 4c max {e04:.2e} | f+3%: LS max {e3:.2f} 4c max {e34:.2f} | f-3%: LS max {e3m:.2f} 4c max {e3m4:.2f}")
