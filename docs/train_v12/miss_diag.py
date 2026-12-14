"""miss_diag.py: dev only. For each missed true hit of the shipped v3b (own profile, LOVO, nested dead-ball): is there any
candidate at min_candidate_conf/keep 0.01 within 0.25 s (scorer reachable) or not (upstream: no shuttle evidence)?
Also: shuttle detections within +-0.3 s of the miss in shuttle.json."""
import sys, json
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from collections import Counter
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']; C = Counter(); probs = []
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k])
    base = replace(EventsConfig(), **{**ev, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)})
    P = c.predict_full(base); low = c.predict_full(replace(base, min_candidate_conf=0.01, keep_threshold=0.01))
    sh = json.load(open(AH.art_dir(INP, k) / 'shuttle.json')); fps = json.load(open(AH.art_dir(INP, k) / 'probe.json'))['fps']
    det = sorted(f['t_ms'] / 1000 for f in sh['points'] if f.get('source') == 'detected')
    import bisect
    for g in c.truth['labels']:
        if g['kind'] != 'pos' or not c.in_window(g['t']): continue
        if any(abs(p['t'] - g['t']) <= .25 for p in P): C['hit_found'] += 1; continue
        q = [p for p in low if abs(p['t'] - g['t']) <= .25]
        n = bisect.bisect(det, g['t'] + .3) - bisect.bisect(det, g['t'] - .3)
        cls = 'cand' if q else 'nocand'
        C[cls] += 1; C[(cls, 'det>=9' if n >= 9 else 'det<9')] += 1
        if q: probs.append(round(max(p['conf'] or 0 for p in q), 2))
    print(k, dict(C), flush=True)
print('FINAL', dict(C)); probs.sort(); print('cand max prob quantiles', [probs[int(i * (len(probs) - 1) / 10)] for i in range(11)] if probs else None)
