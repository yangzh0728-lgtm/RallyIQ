import os, math, random
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
os.environ.setdefault('ROWS', 'ckpt/rows_v2.pkl'); os.environ.setdefault('BLIND', 'labels/blind_v2.json'); os.environ.setdefault('LABELS', 'blind')
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1')
exec(open(S1 / 'scripts/vis_eval.py').read().split("vids = sorted")[0])
XX = np.hstack([L, np.asarray([r['X'] for r in rows], float), np.asarray([[r.get(f, np.nan) for f in ('rise', 'fall', 'oh')] for r in rows], float),
                np.asarray([r['V'] for r in rows], float)])
def rprob(tr, te):
    W, b = fit(L[tr], ZR[tr], y[tr], w[tr], 0.003); S = L[te] + ZR[te] @ W.T + b; S -= S.max(1, keepdims=True); P = np.exp(S); return P / P.sum(1, keepdims=True)
def gbprob(tr, te):
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=0)
    m.fit(XX[tr], y[tr], sample_weight=w[tr]); P = np.full((len(te), K), 1e-4); P[:, m.classes_] = np.clip(m.predict_proba(XX[te]), 1e-4, None); return P / P.sum(1, keepdims=True)
def blend(R_, G_, a): return (np.log(R_) * (1 - a) + np.log(G_) * a).argmax(1)
A = [0.25, 0.5, 0.75]; pred = {'R': np.full(len(rows), -1), 'GB': np.full(len(rows), -1), 'RG': np.full(len(rows), -1)}
cache = {}
for k in sorted(set(keys[own])):
    trm = own & (keys != k); sc = {a: [0, 0] for a in A}
    for k2 in sorted(set(keys[trm])):
        tr2 = np.where(trm & (keys != k2))[0]; te2 = np.where(trm & (keys == k2) & sure)[0]
        if not len(te2): continue
        R_, G_ = rprob(tr2, te2), gbprob(tr2, te2)
        for a in A: sc[a][0] += int((blend(R_, G_, a) == y[te2]).sum()); sc[a][1] += len(te2)
    a = max(A, key=lambda q: sc[q][0] / sc[q][1]); tr = np.where(trm)[0]; te = np.where(keys == k)[0]
    R_, G_ = rprob(tr, te), gbprob(tr, te); pred['R'][te] = R_.argmax(1); pred['GB'][te] = G_.argmax(1); pred['RG'][te] = blend(R_, G_, a); cache[k] = a
    print(k, a, flush=True)
tr = np.where(own)[0]; fr = np.where(fresh)[0]; a = max(set(cache.values()), key=list(cache.values()).count)
R_, G_ = rprob(tr, fr), gbprob(tr, fr); pred['R'][fr] = R_.argmax(1); pred['GB'][fr] = G_.argmax(1); pred['RG'][fr] = blend(R_, G_, a)
res = pred
def acc(p, m): return f"{np.mean(p[m] == y[m]):.3f} ({int(np.sum(p[m] == y[m]))}/{int(m.sum())})"
def ci(a_, b_, m, n=5000):
    rng = random.Random(0); vv = sorted(set(keys[m])); idx = {v: np.where(m & (keys == v))[0] for v in vv}; ds = []
    for _ in range(n):
        ix = np.concatenate([idx[rng.choice(vv)] for _ in vv]); ds.append(np.mean(res[a_][ix] == y[ix]) - np.mean(res[b_][ix] == y[ix]))
    ds.sort(); return f"[{ds[int(.025 * n)]:+.3f}, {ds[int(.975 * n)]:+.3f}]"
for q in res: print(f"{q:5s} own trusted {acc(res[q], own & sure)} | own all {acc(res[q], own)} | fresh {acc(res[q], fresh)}")
print('RG - R: trusted', ci('RG', 'R', own & sure), 'all', ci('RG', 'R', own))
