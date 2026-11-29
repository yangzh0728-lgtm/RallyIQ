"""resid_eval.py: LOVO evaluation of the own residual (and variants) on ckpt/rows_v1.pkl.

Arms: prod = bundled residual as shipped (no refit); base = court x video, no residual;
old = shipped recipe fitted on the 11 old videos' rows (minus the held-out one); all = same recipe on all 17 (minus held-out).
Env: FEATS (default rise,fall,oh,first), LAM (0.003), UW (0.5), ROWS (ckpt/rows_v1.pkl).
Prints trusted / all accuracy per arm, per-video paired bootstrap CI (all vs old, all vs prod), fresh results."""
import os, sys, json, math, pickle, random
from pathlib import Path
from collections import Counter
import numpy as np
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1')
FEATS = os.environ.get('FEATS', 'rise,fall,oh,first').split(',')
LAM = float(os.environ.get('LAM', 0.003)); UW = float(os.environ.get('UW', 0.5))
OLD = {'own_20260324_0245', 'own_20260310_01', 'own_20260320_0239', 'own_20260302_07', 'own_20260324_0241', 'own_20260906_0616',
       'own_20260906_0622', 'own_20260906_0618', 'own_20260906_0619', 'own_20260906_0621', 'own_20260906_0617'}
d = pickle.load(open(S1 / os.environ.get('ROWS', 'ckpt/rows_v1.pkl'), 'rb')); rows, C = d['rows'], d['classes']; K = len(C)
FI = 12  # CM.FEATURES.index('first')


def zrow(r):
    z = []
    for f in FEATS:
        v = r['X'][FI] if f == 'first' else r.get(f)
        miss = v is None or (isinstance(v, float) and math.isnan(v))
        z += [0.0 if miss else float(np.clip(v, -3, 3)), float(miss)]
    return z


L = np.log(np.clip(np.asarray([r['G'] for r in rows]), 1e-4, None)); Z = np.asarray([zrow(r) for r in rows])
y = np.asarray([C.index(r['y']) for r in rows]); sure = np.asarray([r['sure'] for r in rows]); w = np.where(sure, 1.0, UW)
keys = np.asarray([r['key'] for r in rows]); g = np.asarray([r['g'] for r in rows]); own = g == 'own'; fresh = g == 'fresh'
Pprod = np.asarray([r['P_prod'] for r in rows])


def fit(L, Z, y, w, lam=LAM):
    W = np.zeros((K, Z.shape[1])); b = np.zeros(K); m1 = [np.zeros_like(W), np.zeros_like(b)]; m2 = [np.zeros_like(W), np.zeros_like(b)]
    Y = np.eye(K)[y]; ws = w / w.sum()
    for it in range(1, 3001):
        S = L + Z @ W.T + b; S -= S.max(1, keepdims=True); Pq = np.exp(S); Pq /= Pq.sum(1, keepdims=True)
        Gd = (Pq - Y) * ws[:, None]; gW = Gd.T @ Z + 2 * lam * W; gb = Gd.sum(0) + 2 * lam * b
        for j, (p, gg) in enumerate(((W, gW), (b, gb))):
            m1[j] = 0.9 * m1[j] + 0.1 * gg; m2[j] = 0.999 * m2[j] + 0.001 * gg * gg
            p -= 0.05 * (m1[j] / (1 - 0.9 ** it)) / (np.sqrt(m2[j] / (1 - 0.999 ** it)) + 1e-8)
    return W, b


pred = {'base': L.argmax(1), 'prod': Pprod.argmax(1)}
for arm, trmask in (('old', own & np.isin(keys, list(OLD))), ('all', own)):
    p = np.full(len(y), -1)
    for k in sorted(set(keys[own])):
        tr = trmask & (keys != k); W, b = fit(L[tr], Z[tr], y[tr], w[tr]); te = keys == k
        p[te] = (L[te] + Z[te] @ W.T + b).argmax(1)
    W, b = fit(L[trmask], Z[trmask], y[trmask], w[trmask]); p[fresh] = (L[fresh] + Z[fresh] @ W.T + b).argmax(1)
    pred[arm] = p
    if arm == 'all' and os.environ.get('OUT'):
        Path(os.environ['OUT']).write_text(json.dumps({'kind': 'strokes_residual', 'classes': C, 'features': FEATS, 'W': W.round(5).tolist(),
            'b': b.round(5).tolist(), 'meta': {'lam': LAM, 'unsure_w': UW, 'rows': int(own.sum()), 'trusted': int((own & sure).sum()),
            'source': "sam's own videos, train_v11 labels/amateur_v11_eval.json (17 videos)"}}))


def acc(p, m): return f"{np.mean(p[m] == y[m]):.3f} ({int(np.sum(p[m] == y[m]))}/{int(m.sum())})"


def ci(a, b_, m, n=5000):
    rng = random.Random(0); vids = sorted(set(keys[m])); ds = []
    idx = {v: np.where(m & (keys == v))[0] for v in vids}
    for _ in range(n):
        ix = np.concatenate([idx[rng.choice(vids)] for _ in vids])
        ds.append(np.mean(pred[a][ix] == y[ix]) - np.mean(pred[b_][ix] == y[ix]))
    ds.sort(); return f"[{ds[int(.025 * n)]:+.3f}, {ds[int(.975 * n)]:+.3f}]"


newv = own & ~np.isin(keys, list(OLD))
print(f"FEATS={FEATS} LAM={LAM} UW={UW}")
for arm in pred:
    print(f"{arm:5s} own trusted {acc(pred[arm], own & sure)} | own all {acc(pred[arm], own)} | old-11 trusted {acc(pred[arm], own & sure & ~newv)}"
          f" | new-6 trusted {acc(pred[arm], newv & sure)} | fresh {acc(pred[arm], fresh)} sure {acc(pred[arm], fresh & sure)}")
for a, b_ in (('all', 'old'), ('all', 'prod'), ('prod', 'base')):
    print(f"{a} - {b_}: trusted per-video CI {ci(a, b_, own & sure)}")
print('errors (all arm, trusted):', Counter((C[a], C[b_]) for a, b_, s in zip(y, pred['all'], own & sure) if s and a != b_).most_common(8))
