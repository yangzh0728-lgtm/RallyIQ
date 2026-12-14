"""g_post.py: v13 G-post (PLAN.md). Dev videos with audio onsets (train_v8 ckpt/onset). Per video offset = median of
(strongest onset time - hit time) within +-200 ms over predicted hits with prob >= 0.8. Rule: drop a predicted hit with
prob < 0.5 when no onset with ratio >= 4 (v8: hits median 7.6, non-hits 4.2) lies within +-60 ms of t + offset.
Shipped v3b, own profile settings, LOVO scorers, nested dead-ball models. Session-level bootstrap."""
import sys, json, random
sys.path[:0] = ['repo', 'repo/scripts']
import numpy as np
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.events.audio import Onsets
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
ON = Path('~/Desktop/RallyIQ/train_v8/ckpt/onset').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']; res = {}
for k in sorted(T):
    if not (ON / f'{k}.npz').exists(): continue
    o = Onsets.from_npz(ON / f'{k}.npz'); c = AH.AmClip(k, AH.art_dir(INP, k), T[k])
    P = c.predict_full(replace(EventsConfig(), **{**ev, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)}))
    def peak(t, w):
        m = (o.t >= t - w) & (o.t <= t + w)
        if not m.any(): return None, 0.0
        i = np.argmax(np.where(m, o.ratio, -1)); return float(o.t[i]), float(o.ratio[i])
    offs = [peak(p['t'] * 1000, 200)[0] - p['t'] * 1000 for p in P if (p['conf'] or 0) >= .8 and peak(p['t'] * 1000, 200)[0] is not None]
    off = float(np.median(offs)) if offs else 0.0
    Q = [p for p in P if (p['conf'] or 0) >= .5 or peak(p['t'] * 1000 + off, 60)[1] >= 4.0]
    res[k] = {n: {x: AH.score_clip(c, pr)[x] for x in ('tp', 'fp', 'fn')} for n, pr in (('base', P), ('G', Q))}
    print(k, 'offset ms', round(off), len(P), '->', len(Q), res[k], flush=True)
json.dump(res, open('ckpt/t_gpost.json', 'w'))
S = {}
for k in res: S.setdefault(k[4:12], []).append(k)
def f1(ks, n): t = [sum(res[k][n][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
for s, ks in sorted(S.items()): print('session', s, len(ks), round(f1(ks, 'base'), 4), round(f1(ks, 'G'), 4))
sess = sorted(S); rng = random.Random(0)
d = sorted(f1(sum((S[s] for s in draw), []), 'G') - f1(sum((S[s] for s in draw), []), 'base') for draw in ([rng.choice(sess) for _ in sess] for _ in range(5000)))
ks = sorted(res); print(f'dev with audio ({len(ks)} videos, {len(sess)} sessions): {f1(ks, "base"):.4f} -> {f1(ks, "G"):.4f} session CI [{d[125]:+.4f}, {d[4875]:+.4f}]')
