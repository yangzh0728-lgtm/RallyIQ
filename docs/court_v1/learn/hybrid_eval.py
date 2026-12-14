"""Learned rough H -> chamfer snap to line mask (white and blue, keep better support). Writes learn/eval_hybrid.json"""
import json, sys, os, collections
import numpy as np, cv2
sys.path.insert(0, "scripts"); import cfit, courteval as ce
L = "/Volumes/T7/RallyIQ_training/court_v1/learn/"
R = sum([json.load(open(f"{L}eval_fold{f}.json")) for f in range(4)], [])
out = []
for r in R:
    if r["H"] is None: out.append({**r, "hyb_err": None}); continue
    im = cv2.imread(r["img"]); H0 = np.array(r["H"])
    best = None
    for mode in ("white", "blue"):
        m, _ = cfit.line_mask(im, mode); dist = cv2.distanceTransform(255 - m, cv2.DIST_L2, 3)
        try:
            H = cfit.refine(H0, dist, trunc_seq=(40, 20, 10, 5, 3), max_move=(80, 40, 20, 10, 5))
        except Exception:
            continue
        s = cfit.support(H, dist)[1]
        if best is None or s > best[0]: best = (s, H, mode)
    gt = [s for s in json.load(open(L + "samples.json")) if s["img"] == r["img"]][0]["H"]
    e = ce.errors(best[1], gt) if best else {"court_err_m": None}
    out.append({**r, "hyb_err": e["court_err_m"], "hyb_support": best[0] if best else None, "hyb_mode": best[2] if best else None, "H_hyb": best[1].tolist() if best else None})
    print(r["key"], r["court_err_m"], "->", e["court_err_m"], flush=True)
json.dump(out, open(L + "eval_hybrid.json", "w"))
ok0 = sum(1 for o in out if o["court_err_m"] is not None and o["court_err_m"] < 0.3)
ok1 = sum(1 for o in out if o["hyb_err"] is not None and o["hyb_err"] < 0.3)
print("learned", ok0, "hybrid", ok1, "of", len(out))
