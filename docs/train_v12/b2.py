"""b2.py: v12 B2 (PLAN.md amendment): post-rule on the shipped v3b predictions (same LOVO scorers / nested dead-ball models
as tune.py): two consecutive predicted hits on the same side < 0.45 s apart = one swing -> keep the more confident."""
import sys, json, random
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/amateur_v11_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
res = {}
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k])
    P = sorted(c.predict_full(replace(EventsConfig(), **{**AH.AMATEUR_BASE, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)})), key=lambda p: p['t'])
    Q = []
    for p in P:
        if Q and p['side'] and p['side'] == Q[-1]['side'] and p['t'] - Q[-1]['t'] < 0.45:
            if (p['conf'] or 0) > (Q[-1]['conf'] or 0): Q[-1] = p
            continue
        Q.append(p)
    res[k] = {n: {x: AH.score_clip(c, pr)[x] for x in ('tp', 'fp', 'fn')} for n, pr in (('v3b', P), ('B2', Q))}
    print(k, len(P), len(Q), flush=True)
json.dump(res, open('ckpt/t_b2.json', 'w'))
QA = {'own_20260529_0003', 'own_20260529_0004', 'own_20260529_0006', 'own_20260529_0008', 'own_20260906_0615', 'own_20260906_0620'}
def f1(ks, n): t = [sum(res[k][n][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
rng = random.Random(0)
for name, ks in (('all', sorted(res)), ('qa6', sorted(QA))):
    d = sorted(f1(s, 'B2') - f1(s, 'v3b') for s in ([rng.choice(ks) for _ in ks] for _ in range(5000)))
    print(f'{name}: {f1(ks, "v3b"):.4f} -> {f1(ks, "B2"):.4f} CI [{d[125]:+.4f}, {d[4875]:+.4f}]')
