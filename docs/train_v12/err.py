"""err.py: error breakdown of the shipped v3b + B2 on the 25 own videos (LOVO scorers, nested dead-ball models)."""
import sys, json
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from collections import Counter
from rallyiq.events.config import EventsConfig
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/amateur_v11_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
C = Counter()
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k])
    P = c.predict_full(replace(EventsConfig(), **{**AH.AMATEUR_BASE, 'one_swing_ms': 450, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)}))
    P = [p for p in P if c.in_window(p['t'])]; labs = c.truth['labels']; pos = [g for g in labs if g['kind'] == 'pos']
    for p in P:
        g = min(labs, key=lambda g: abs(g['t'] - p['t'])) if labs else None
        d = abs(g['t'] - p['t']) if g else 9
        if d <= .25: C[('pred', g['kind'])] += 1
        elif d <= .5: C[('pred', 'near_label_0.25-0.5s')] += 1
        else:
            nxt = min((abs(q['t'] - p['t']) for q in pos), default=9)
            C[('pred', 'far_from_any_label' if nxt > 2 else 'inside_rally_no_label')] += 1
    for g in pos:
        d = min((abs(p['t'] - g['t']) for p in P), default=9)
        if d > .25:
            gap = sorted(abs(q['t'] - g['t']) for q in pos if q is not g)[:1]
            C[('miss', 'timing_0.25-0.5' if d <= .5 else ('fast_exchange<0.6s' if gap and gap[0] < .6 else 'other'))] += 1
for k, v in sorted(C.items()): print(k, v)
