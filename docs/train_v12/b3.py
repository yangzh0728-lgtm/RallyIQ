"""b3.py: v13 B3 (PLAN.md). Move each predicted hit to the peak of s(t) = 0.5 wrist + 0.3 elbow + 0.2 shoulder speed
(torso lengths / s, max over left/right and over the players on the hitter's side) within +-w ms when the peak is >= q x the
median of s over +-2 s. (w, q) in {80, 120} x {2, 3}, nested leave-one-session-out. Dev only, session bootstrap."""
import sys, json, random, bisect
sys.path[:0] = ['repo', 'repo/scripts']
import numpy as np
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']; GRID = [(w, q) for w in (80, 120) for q in (2, 3)]; res = {}
W = {9: .5, 10: .5, 7: .3, 8: .3, 5: .2, 6: .2}
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k]); fps = c.fps
    P = c.predict_full(replace(EventsConfig(), **{**ev, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)}))
    # per side: frame -> s
    prev = {}; S = {'near': {}, 'far': {}}
    for f in c.poses:
        for p in f.players:
            kp = p.keypoints
            if not kp or p.side not in S or len(kp) < 13: continue
            def xy(i):
                v = kp[i]; return None if v.confidence < .3 else np.array((v.x, v.y), float)
            sh = [xy(5), xy(6)]; hp = [xy(11), xy(12)]
            if any(v is None for v in sh + hp): continue
            torso = np.linalg.norm((sh[0] + sh[1]) / 2 - (hp[0] + hp[1]) / 2)
            if torso < 5: continue
            q = prev.get(p.player_id)
            if q is not None and 0 < f.frame - q[0] <= 4:
                dt = (f.frame - q[0]) / fps; s = 0.0
                for side_pair in ((9, 7, 5), (10, 8, 6)):
                    s = max(s, sum(W[i] * np.linalg.norm(xy(i) - q[1][i]) / torso / dt for i in side_pair if xy(i) is not None and q[1].get(i) is not None))
                S[p.side][f.frame] = max(S[p.side].get(f.frame, 0), s)
            prev[p.player_id] = (f.frame, {i: xy(i) for i in W})
    keys = {sd: sorted(v) for sd, v in S.items()}
    out = {'base': P}
    for w, q in GRID:
        Q = []
        for p in P:
            sd = p['side']; f0 = round(p['t'] * fps)
            if sd not in S or not keys[sd]: Q.append(p); continue
            ks = keys[sd]; lo, hi = bisect.bisect_left(ks, f0 - round(2 * fps)), bisect.bisect_right(ks, f0 + round(2 * fps))
            win = [S[sd][x] for x in ks[lo:hi]]
            near = [x for x in ks[lo:hi] if abs(x - f0) <= w / 1000 * fps]
            if not win or not near: Q.append(p); continue
            b = max(near, key=lambda x: S[sd][x])
            Q.append({**p, 't': b / fps} if S[sd][b] >= q * max(np.median(win), 1e-6) else p)
        out[f'{w}_{q}'] = Q
    res[k] = {n: {x: AH.score_clip(c, pr)[x] for x in ('tp', 'fp', 'fn')} for n, pr in out.items()}
    print(k, res[k]['base'], res[k]['120_2'], flush=True)
json.dump(res, open('ckpt/t_b3.json', 'w'))
SS = {}
for k in res: SS.setdefault(k[4:12], []).append(k)
def f1(ks, n): t = [sum(res[k][n][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
names = [f'{w}_{q}' for w, q in GRID]
ch = {s: max(names, key=lambda n: f1([k for s2 in SS if s2 != s for k in SS[s2]], n)) for s in SS}
for k in res: res[k]['nested'] = res[k][ch[k[4:12]]]
for s, ks in sorted(SS.items()): print('session', s, len(ks), ch[s], round(f1(ks, 'base'), 4), round(f1(ks, 'nested'), 4))
sess = sorted(SS); rng = random.Random(0)
d = sorted(f1(sum((SS[s] for s in dr), []), 'nested') - f1(sum((SS[s] for s in dr), []), 'base') for dr in ([rng.choice(sess) for _ in sess] for _ in range(5000)))
ks = sorted(res); print(f'dev ({len(ks)} videos): {f1(ks, "base"):.4f} -> {f1(ks, "nested"):.4f} session CI [{d[125]:+.4f}, {d[4875]:+.4f}]')
