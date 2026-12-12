"""test_score.py: the round's single locked-test score (PLAN.md use (a)): shipped v3b (full model; it never saw these videos),
own profile, dead-ball full model, on labels/test_hardview.json (sha256 frozen in PLAN.md). Per video + pooled F1, video bootstrap CI."""
import sys, json, random, hashlib
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
LAB = Path('labels/test_hardview.json')
assert hashlib.sha256(LAB.read_bytes()).hexdigest() == '3aee1123cb36a316a1a307b60bcffe7b9dc3786c7219a62de23e9513001fc370'
INP = Path('inputs'); T = AH.load_truth(INP, LAB)
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5/full.json').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug/full.json').expanduser()
ev = config_from_env(profile='own')['events']; res = {}
cfg = replace(EventsConfig(), **{**ev, 'hit_scorer': str(L5), 'dead_ball': str(DD)})
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k]); s = AH.score_clip(c, c.predict_full(cfg)); res[k] = {x: s[x] for x in ('tp', 'fp', 'fn')}
    t = res[k]; print(k, t, round(2 * t['tp'] / max(2 * t['tp'] + t['fp'] + t['fn'], 1), 4), flush=True)
json.dump(res, open('ckpt/t_test_hardview.json', 'w'))
def f1(ks): t = [sum(res[k][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
ks = sorted(res); rng = random.Random(0); b = sorted(f1([rng.choice(ks) for _ in ks]) for _ in range(5000))
print(f'locked hard-view test ({len(ks)} videos): shipped v3b F1 {f1(ks):.4f}, video bootstrap 95% [{b[125]:.4f}, {b[4875]:.4f}]')
