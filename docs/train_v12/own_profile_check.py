"""own_profile_check.py: v3b and v3b+B2 on the 21 dev videos with EventsConfig built ONLY from config_from_env(profile='own')
(audit item 3), LOVO scorers + nested dead-ball models as tune.py."""
import sys, json
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']; tot = {}
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k])
    for n, extra in (('v3b', {}), ('B2', {'one_swing_ms': 450.0})):
        cfg = replace(EventsConfig(), **{**ev, **extra, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)})
        s = AH.score_clip(c, c.predict_full(cfg)); t = tot.setdefault(n, [0, 0, 0])
        for i, x in enumerate(('tp', 'fp', 'fn')): t[i] += s[x]
for n, t in tot.items(): print(n, t, round(2 * t[0] / (2 * t[0] + t[1] + t[2]), 4))
