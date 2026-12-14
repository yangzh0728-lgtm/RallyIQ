"""fb_transfer.py: train a classifier on FineBadminton hitter-crop embeddings (match-grouped holdout reported), apply to own
crops, and test RF = residual + FB log-probs (LOVO, lambda nested) against R on rows_v1 / blind_v1."""
import os, glob, json, math, random
from pathlib import Path
import numpy as np, torch
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1')
C = ['block', 'clear', 'cross_net', 'drive', 'drop', 'lift', 'long_serve', 'net_kill', 'net_shot', 'push', 'short_serve', 'smash']
MAP = {'kill': 'smash', 'net lift': 'lift', 'push shot': 'push', 'drop shot': 'drop', 'cross-court net shot': 'cross_net', 'net shot': 'net_shot',
       'net kill': 'net_kill', 'block': 'block', 'drive': 'drive', 'clear': 'clear'}
FR = [1, 2, 3, 4, 5]
X, Y, G = [], [], []
for f in sorted(glob.glob(str(S1 / 'ckpt/fb_emb/*.npz'))):
    d = np.load(f)
    for e, ok, t, s in zip(d['E'], d['ok'], d['type'], d['sub']):
        if not ok: continue
        c = ('short_serve' if 'short' in s else 'long_serve') if t == 'serve' else MAP.get(str(t))
        if c is None: continue
        X.append(e[FR].astype(np.float32).reshape(-1)); Y.append(C.index(c)); G.append(Path(f).stem)
X = np.asarray(X); Y = np.asarray(Y); G = np.asarray(G); print('FB rows', len(Y), np.bincount(Y, minlength=12))
mu, sd = X.mean(0), X.std(0) + 1e-6
def train(Xt, Yt, epochs=30):
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(256, 12))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); xt = torch.tensor((Xt - mu) / sd); yt = torch.tensor(Yt)
    for ep in range(epochs):
        perm = torch.randperm(len(yt))
        for k in range(0, len(yt), 256):
            ix = perm[k:k + 256]; loss = torch.nn.functional.cross_entropy(net(xt[ix]), yt[ix]); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
vids = sorted(set(G)); te = np.isin(G, vids[::5])
net = train(X[~te], Y[~te])
with torch.no_grad(): p = net(torch.tensor((X[te] - mu) / sd)).argmax(1).numpy()
print('FB held-out matches acc %.3f' % np.mean(p == Y[te]))
net = train(X, Y)
E = np.load(S1 / 'ckpt/emb_dinov2s.npz'); V = (E['E'][:, FR] * E['ok'][:, FR, None]).reshape(len(E['E']), -1)
with torch.no_grad(): LP = torch.log_softmax(net(torch.tensor((V - mu) / sd).float()), 1).numpy()
np.save(S1 / 'ckpt/fb_logp_own.npy', LP)
os.environ.update(LABELS='blind', ROWS='ckpt/rows_v1.pkl', BLIND='labels/blind_v1.json')
src = open(S1 / 'scripts/vis_eval.py').read().split("vids = sorted")[0]; exec(src)
print('FB classifier alone on own (blind) all %.3f' % np.mean(LP[own].argmax(1) == y[own]))
ZF = np.hstack([ZR, LP / 5.0])
src2 = open(S1 / 'scripts/ctx_eval.py').read(); runsrc = src2[src2.index('def run('):src2.index('res = {')]; exec(runsrc)
res = {'prod': Pprod.argmax(1), 'R': run(ZR, [0.003]), 'RF': run(ZF, [0.003, 0.01, 0.03, 0.1])}
def acc(p, m): return f"{np.mean(p[m] == y[m]):.3f} ({int(np.sum(p[m] == y[m]))}/{int(m.sum())})"
def ci(a, b_, m, n=5000):
    rng = random.Random(0); vv = sorted(set(keys[m])); idx = {v: np.where(m & (keys == v))[0] for v in vv}; ds = []
    for _ in range(n):
        ix = np.concatenate([idx[rng.choice(vv)] for _ in vv]); ds.append(np.mean(res[a][ix] == y[ix]) - np.mean(res[b_][ix] == y[ix]))
    ds.sort(); return f"[{ds[int(.025 * n)]:+.3f}, {ds[int(.975 * n)]:+.3f}]"
for a in res: print(f"{a:5s} own trusted {acc(res[a], own & sure)} | own all {acc(res[a], own)} | fresh {acc(res[a], fresh)}")
print('RF - R: trusted', ci('RF', 'R', own & sure), 'all', ci('RF', 'R', own))
