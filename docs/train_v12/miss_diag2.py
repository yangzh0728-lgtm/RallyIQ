"""miss_diag2.py: dev only. Misses of shipped v3b with no candidate at 0.01: split into outside-rally / NMS-suppressed /
no turn-or-speed point; and how many get a candidate under relaxed generation (turn 20 deg, speed ratio 1.15, gap 180 ms)."""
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
ev = config_from_env(profile='own')['events']; C = Counter()
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k])
    base = replace(EventsConfig(), **{**ev, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)})
    P = c.predict_full(base); lowc = replace(base, min_candidate_conf=0.01, keep_threshold=0.01)
    low = c.predict_full(lowc); rall = [(r.start_ms / 1000, r.end_ms / 1000) for r in c.run(lowc)]
    nonms = c.predict_full(replace(lowc, min_hit_gap_ms=120.0))
    relax = c.predict_full(replace(lowc, min_turn_deg=20.0, speed_jump_ratio=1.15, min_hit_gap_ms=180.0))
    for g in c.truth['labels']:
        if g['kind'] != 'pos' or not c.in_window(g['t']): continue
        if any(abs(p['t'] - g['t']) <= .25 for p in P) or any(abs(p['t'] - g['t']) <= .25 for p in low): continue
        inr = any(a - .3 <= g['t'] <= b + .3 for a, b in rall)
        C['nocand'] += 1; C['in_rally' if inr else 'outside_rally'] += 1
        if any(abs(p['t'] - g['t']) <= .25 for p in nonms): C['found_gap120'] += 1
        if any(abs(p['t'] - g['t']) <= .25 for p in relax): C['found_relaxed'] += 1
    print(k, dict(C), flush=True)
print('FINAL', dict(C))
