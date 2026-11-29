"""vis_eval.py: LOVO residual layer on log p(court x video) with optional hitter-crop embedding features.

Arms (all refit inside each held-out-video fold, lambda by inner LOVO over LAMS):
  R  = own residual features only (rise/fall/oh/first)     [= the S recipe]
  RV = R + PCA(k) of crop embeddings (frames FRAMES, CLS+mean-patch), PCA / scaler fitted on the fold's training rows
Also prints prod (bundled residual, as shipped).
Env: EMB (ckpt/emb_dinov2s.npz), K (32), FRAMES (1,2,3,4,5), LAMS (0.003,0.01,0.03,0.1), LABELS (old|blind), MASK (trusted|all)
"""
import os, sys, json, math, pickle, random
from pathlib import Path
import numpy as np
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1')
d = pickle.load(open(S1 / os.environ.get('ROWS', 'ckpt/rows_v1.pkl'), 'rb')); rows, C = d['rows'], d['classes']; K = len(C)
E = np.load(S1 / os.environ.get('EMB', 'ckpt/emb_dinov2s.npz')); EM, OK = E['E'], E['ok']
FR = [int(x) for x in os.environ.get('FRAMES', '1,2,3,4,5').split(',')]; KP = int(os.environ.get('K', 32))
LAMS = [float(x) for x in os.environ.get('LAMS', '0.003,0.01,0.03,0.1').split(',')]; UW = 0.5
y = np.full(len(rows), -1); sure = np.zeros(len(rows), bool)
if os.environ.get('LABELS', 'old') == 'blind':
    bl = json.load(open(S1 / os.environ.get('BLIND', 'labels/blind_v1.json')))
    for i, r in enumerate(rows):
        b = bl.get(str(i))
        if b and b['label'] in C: y[i] = C.index(b['label']); sure[i] = b['trusted']
else:
    for i, r in enumerate(rows): y[i] = C.index(r['y']); sure[i] = r['sure']
keys = np.asarray([r['key'] for r in rows]); g = np.asarray([r['g'] for r in rows])
own = (g == 'own') & (y >= 0); fresh = (g == 'fresh') & (y >= 0)
L = np.log(np.clip(np.asarray([r['G'] for r in rows]), 1e-4, None)); Pprod = np.asarray([r['P_prod'] for r in rows])
def zr(r):
    z = []
    for f in ('rise', 'fall', 'oh', 'first'):
        v = r['X'][12] if f == 'first' else r.get(f); miss = v is None or (isinstance(v, float) and math.isnan(v))
        z += [0.0 if miss else float(np.clip(v, -3, 3)), float(miss)]
    return z
ZR = np.asarray([zr(r) for r in rows])
V = (EM[:, FR] * OK[:, FR].astype(float)[:, :, None]).reshape(len(EM), -1) if len(EM) == len(rows) else None
w = np.where(sure, 1.0, UW)

def fit(L, Z, y, w, lam, iters=1500):
    W = np.zeros((K, Z.shape[1])); b = np.zeros(K); m1 = [np.zeros_like(W), np.zeros_like(b)]; m2 = [np.zeros_like(W), np.zeros_like(b)]
    Y = np.eye(K)[y]; ws = w / w.sum()
    for it in range(1, iters + 1):
        S = L + Z @ W.T + b; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) * ws[:, None]; gW = G.T @ Z + 2 * lam * W; gb = G.sum(0) + 2 * lam * b
        for j, (p, gg) in enumerate(((W, gW), (b, gb))):
            m1[j] = 0.9 * m1[j] + 0.1 * gg; m2[j] = 0.999 * m2[j] + 0.001 * gg * gg
            p -= 0.05 * (m1[j] / (1 - 0.9 ** it)) / (np.sqrt(m2[j] / (1 - 0.999 ** it)) + 1e-8)
    return W, b

def feats(tr, arm):
    if arm == 'R': return lambda ix: ZR[ix]
    mu = V[tr].mean(0); Xc = V[tr] - mu
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False); P = Vt[:KP].T
    sd = (Xc @ P).std(0) + 1e-6
    return lambda ix: np.hstack([ZR[ix], ((V[ix] - mu) @ P) / sd])

def run(arm, train_mask, test_vids):
    pred = np.full(len(rows), -1); lam_used = {}
    for k in test_vids:
        trm = train_mask & (keys != k)
        if len(LAMS) > 1:
            best = None
            for lam in LAMS:
                ok = n = 0
                for k2 in sorted(set(keys[trm])):
                    tr2 = trm & (keys != k2); te2 = np.where(trm & (keys == k2) & sure)[0]
                    if not len(te2): continue
                    F = feats(np.where(tr2)[0], arm); i2 = np.where(tr2)[0]
                    W, b = fit(L[i2], F(i2), y[i2], w[i2], lam, 600)
                    ok += int(((L[te2] + F(te2) @ W.T + b).argmax(1) == y[te2]).sum()); n += len(te2)
                if best is None or ok / n > best[0]: best = (ok / n, lam)
            lam = best[1]
        else: lam = LAMS[0]
        lam_used[k] = lam; itr = np.where(trm)[0]; F = feats(itr, arm); W, b = fit(L[itr], F(itr), y[itr], w[itr], lam)
        te = np.where(keys == k)[0]; pred[te] = (L[te] + F(te) @ W.T + b).argmax(1)
    return pred, lam_used

vids = sorted(set(keys[own]))
res = {'prod': Pprod.argmax(1)}
for arm in os.environ.get('ARMS', 'R,RV').split(','):
    p, lu = run(arm, own, vids)
    itr = np.where(own)[0]; lam = max(set(lu.values()), key=list(lu.values()).count)
    F = feats(itr, arm); W, b = fit(L[itr], F(itr), y[itr], w[itr], lam); fr = np.where(fresh)[0]
    p[fr] = (L[fr] + F(fr) @ W.T + b).argmax(1); res[arm] = p; print(arm, 'lambdas', lu, flush=True)

def acc(p, m): return f"{np.mean(p[m] == y[m]):.3f} ({int(np.sum(p[m] == y[m]))}/{int(m.sum())})"
def ci(a, b_, m, n=5000):
    rng = random.Random(0); vv = sorted(set(keys[m])); idx = {v: np.where(m & (keys == v))[0] for v in vv}; ds = []
    for _ in range(n):
        ix = np.concatenate([idx[rng.choice(vv)] for _ in vv]); ds.append(np.mean(res[a][ix] == y[ix]) - np.mean(res[b_][ix] == y[ix]))
    ds.sort(); return f"[{ds[int(.025 * n)]:+.3f}, {ds[int(.975 * n)]:+.3f}]"
print(f"LABELS={os.environ.get('LABELS', 'old')} EMB={os.environ.get('EMB', 'ckpt/emb_dinov2s.npz')} K={KP} FRAMES={FR}")
for a in res:
    print(f"{a:5s} own trusted {acc(res[a], own & sure)} | own all {acc(res[a], own)} | fresh {acc(res[a], fresh)} sure {acc(res[a], fresh & sure)}")
for a, b_ in (('RV', 'R'), ('RV', 'prod'), ('R', 'prod')):
    if a in res and b_ in res:
        print(f"{a} - {b_}: trusted CI {ci(a, b_, own & sure)} | all CI {ci(a, b_, own)}")
