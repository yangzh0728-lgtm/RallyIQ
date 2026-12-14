"""ctx_eval.py: residual (R) vs residual + rally context (RC: prev/next shot's log p(court x video), same rally, + missing flags).
LOVO on rows_v2 with blind_v2 labels; lambda by inner LOVO."""
import os, math, json, pickle, random
from pathlib import Path
import numpy as np
os.environ.setdefault('ROWS', 'ckpt/rows_v2.pkl'); os.environ.setdefault('BLIND', 'labels/blind_v2.json'); os.environ.setdefault('LABELS', 'blind')
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1')
src = open(S1 / 'scripts/vis_eval.py').read().split("vids = sorted")[0]; exec(src)
SH = d['shots']
def ctx(r):
    s = SH[r['key']]; j = r['j']; out = []
    for dj in (-1, 1):
        q = j + dj
        if 0 <= q < len(s['ids']) and s['rally'][q] is not None and s['rally'][q] == s['rally'][j]:
            out += list(np.log(np.clip(s['G'][q], 1e-4, None)) + 4.0) + [0.0]
        else: out += [0.0] * K + [1.0]
    return out
ZC = np.asarray([ctx(r) for r in rows])
ZRC = np.hstack([ZR, ZC])
def run(Z, lams):
    pred = np.full(len(rows), -1)
    for k in sorted(set(keys[own])):
        trm = own & (keys != k); best = None
        for lam in lams:
            ok = n = 0
            for k2 in sorted(set(keys[trm])):
                tr2 = np.where(trm & (keys != k2))[0]; te2 = np.where(trm & (keys == k2) & sure)[0]
                if not len(te2): continue
                W, b = fit(L[tr2], Z[tr2], y[tr2], w[tr2], lam, 600); ok += int(((L[te2] + Z[te2] @ W.T + b).argmax(1) == y[te2]).sum()); n += len(te2)
            if best is None or ok / n > best[0]: best = (ok / n, lam)
        itr = np.where(trm)[0]; W, b = fit(L[itr], Z[itr], y[itr], w[itr], best[1]); te = np.where(keys == k)[0]
        pred[te] = (L[te] + Z[te] @ W.T + b).argmax(1)
    itr = np.where(own)[0]; W, b = fit(L[itr], Z[itr], y[itr], w[itr], best[1]); fr = np.where(fresh)[0]; pred[fr] = (L[fr] + Z[fr] @ W.T + b).argmax(1)
    return pred
res = {'prod': Pprod.argmax(1), 'R': run(ZR, [0.003]), 'RC': run(ZRC, [0.003, 0.01, 0.03, 0.1])}
def acc(p, m): return f"{np.mean(p[m] == y[m]):.3f} ({int(np.sum(p[m] == y[m]))}/{int(m.sum())})"
def ci(a, b_, m, n=5000):
    rng = random.Random(0); vv = sorted(set(keys[m])); idx = {v: np.where(m & (keys == v))[0] for v in vv}; ds = []
    for _ in range(n):
        ix = np.concatenate([idx[rng.choice(vv)] for _ in vv]); ds.append(np.mean(res[a][ix] == y[ix]) - np.mean(res[b_][ix] == y[ix]))
    ds.sort(); return f"[{ds[int(.025 * n)]:+.3f}, {ds[int(.975 * n)]:+.3f}]"
for a in res: print(f"{a:5s} own trusted {acc(res[a], own & sure)} | own all {acc(res[a], own)} | fresh {acc(res[a], fresh)}")
print('RC - R: trusted', ci('RC', 'R', own & sure), 'all', ci('RC', 'R', own))
