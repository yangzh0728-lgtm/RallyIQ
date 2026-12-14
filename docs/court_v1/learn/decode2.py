"""Hypothesis-verify decoding: candidates = top peaks per keypoint channel; random 4-point hypotheses;
score = predicted keypoint heat at all projected keypoints + predicted line prob along projected court lines."""
import json, sys, os, random
import numpy as np, cv2, torch
sys.path.insert(0, "learn"); sys.path.insert(0, "scripts")
sys.argv = [sys.argv[0], "0"] + sys.argv[1:]
import train as T, courteval as ce
L = T.OUT
LS = np.concatenate([np.linspace(a, b, 40) for a, b in T.SEG])

def peaks(m, n=3, thr=0.1):
    t = torch.from_numpy(m)[None, None]
    mx = torch.nn.functional.max_pool2d(t, 5, 1, 2)[0, 0].numpy()
    ys, xs = np.where((m == mx) & (m > thr))
    o = np.argsort(-m[ys, xs])[:n]
    return [(xs[i], ys[i], m[ys[i], xs[i]]) for i in o]

def score(Hs, hm, ln):
    """Hs court->stride-4 map coords"""
    h, w = ln.shape
    q, z = T.proj(Hs, np.array(T.KP))
    s = 0.0
    for k, ((x, y), zz) in enumerate(zip(q, z)):
        if zz > 0 and 0 <= x < w - 1 and 0 <= y < h - 1: s += hm[k, int(round(y)), int(round(x))]
    p, zz = T.proj(Hs, LS)
    ok = (zz > 0) & (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    if ok.sum() < 20: return -1
    s += 0.05 * ln[np.round(p[ok, 1]).astype(int), np.round(p[ok, 0]).astype(int)].sum()
    return s

def decode2(out, iters=1500, seed=0):
    hm = torch.sigmoid(out[:T.K]).cpu().numpy(); ln = torch.sigmoid(out[T.K]).cpu().numpy()
    cands = [(k, x, y, v) for k in range(T.K) for (x, y, v) in peaks(hm[k])]
    if len(set(c[0] for c in cands)) < 4: return None
    rng = random.Random(seed); best = (-1, None)
    w = np.array([c[3] for c in cands]); w = w / w.sum()
    idx = list(range(len(cands)))
    for _ in range(iters):
        pick = []
        while len(pick) < 4:
            i = rng.choices(idx, weights=w)[0]
            if cands[i][0] not in [cands[j][0] for j in pick]: pick.append(i)
        src = np.float32([T.KP[cands[i][0]] for i in pick]); dst = np.float32([(cands[i][1], cands[i][2]) for i in pick])
        try: Hs = cv2.getPerspectiveTransform(src, dst).astype(float)
        except cv2.error: continue
        s = score(Hs, hm, ln)
        if s > best[0]: best = (s, Hs)
    if best[1] is None: return None
    # refit on inliers: all candidates within 2 cells of the best H's projection
    Hs = best[1]; q, _ = T.proj(Hs, np.array(T.KP))
    inl = [(T.KP[k], (x, y)) for (k, x, y, v) in cands if np.hypot(q[k][0] - x, q[k][1] - y) < 2.0]
    if len(inl) >= 5:
        H2, _ = cv2.findHomography(np.float64([a for a, b in inl]), np.float64([b for a, b in inl]), 0)
        if H2 is not None and score(H2, hm, ln) >= best[0] * 0.98: Hs = H2
    S = np.diag([T.R * 1920 / T.IW, T.R * 1080 / T.IH, 1.0])  # stride-4 map -> 1920 px (approx, ignores half-pixel)
    return S @ Hs

def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res = []
    for f in range(4):
        net = T.Net().to(dev); net.load_state_dict(torch.load(f"{L}/net_fold{f}.pt", map_location=dev, weights_only=True)); net.eval()
        te = [s for s in T.S if s["hall"] in T.FOLDS[f]]; ds = T.DS(te, False)
        with torch.no_grad():
            for i, s in enumerate(te):
                x, _, _ = ds[i]; o = net(x[None].to(dev))[0]
                H = decode2(o)
                e = ce.errors(H, s["H"])
                res.append({"img": s["img"], "key": s["key"], "hall": s["hall"], **e, "H": None if H is None else H.tolist()})
        print("fold", f, sum(1 for r in res if r["court_err_m"] is not None and r["court_err_m"] < 0.3), len(res), flush=True)
    json.dump(res, open(f"{L}/eval_decode2.json", "w"))
main()
