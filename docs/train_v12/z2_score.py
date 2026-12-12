"""z2_score.py: v12 Z2 (PLAN.md). v3b recipe + 300 AICUP clips, trained on DEV labels only (ckpt/lovo_Z2, LOVO), vs the
shipped v3b LOVO models (train_v4 lovo_B5) on the 21 dev videos; own profile, nested dead-ball as in i_rule.py.
Per-video and session-level bootstrap (5000). Locked test not touched."""
import sys, json, random
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); Z2 = Path('ckpt/lovo_Z2').resolve()
DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']; res = {}
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k]); res[k] = {}
    for n, d in (('base', L5), ('z2', Z2)):
        assert n == 'base' or (d / f'lovo_{k}.json').exists(), k
        cfg = replace(EventsConfig(), **{**ev, 'hit_scorer': pick(d, k), 'dead_ball': pick(DD, k)})
        s = AH.score_clip(c, c.predict_full(cfg)); res[k][n] = {x: s[x] for x in ('tp', 'fp', 'fn')}
    print(k, res[k], flush=True)
json.dump(res, open('ckpt/t_z2.json', 'w'))
def f1(ks, n): t = [sum(res[k][n][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
S = {}
for k in res: S.setdefault(k[4:12], []).append(k)
ks = sorted(res); rng = random.Random(0)
dv = sorted(f1(b, 'z2') - f1(b, 'base') for b in ([rng.choice(ks) for _ in ks] for _ in range(5000)))
sess = sorted(S); rng = random.Random(0)
ds = sorted(f1(sum((S[s] for s in dr), []), 'z2') - f1(sum((S[s] for s in dr), []), 'base') for dr in ([rng.choice(sess) for _ in sess] for _ in range(5000)))
for s in sess: print('session', s, len(S[s]), round(f1(S[s], 'base'), 4), round(f1(S[s], 'z2'), 4))
print(f'dev ({len(ks)} videos, {len(sess)} sessions): v3b {f1(ks, "base"):.4f} -> Z2 {f1(ks, "z2"):.4f}; video CI [{dv[125]:+.4f}, {dv[4875]:+.4f}]; session CI [{ds[125]:+.4f}, {ds[4875]:+.4f}]')
