"""i_rule.py: v13 I (PLAN.md). Rallies of the own pipeline with predicted hits < 0.5 x duration_s: in each gap > 2 s between
its hits (incl. rally start/end) admit the best low-threshold candidate (min_candidate_conf/keep 0.1 run) with prob >= p_low.
p_low in {0.15, 0.2} chosen by nested leave-one-session-out. Dev only; session-level bootstrap."""
import sys, json, random
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']; PL = (0.15, 0.2); res = {}
for k in sorted(T):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k]); base = replace(EventsConfig(), **{**ev, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)})
    rallies = [(r.start_ms / 1000, r.end_ms / 1000) for r in c.run(base)]
    P = c.predict_full(base); low = c.predict_full(replace(base, min_candidate_conf=0.1, keep_threshold=0.1))
    out = {'base': P}
    for pl in PL:
        add = []
        for a, b in rallies:
            hs = sorted(p['t'] for p in P if a - .3 <= p['t'] <= b + .3)
            if len(hs) >= 0.5 * (b - a): continue
            edges = [a] + hs + [b]
            for x, y in zip(edges, edges[1:]):
                if y - x <= 2: continue
                cand = [q for q in low if x + .3 < q['t'] < y - .3 and (q['conf'] or 0) >= pl]
                if cand: add.append(max(cand, key=lambda q: q['conf']))
        out[pl] = P + add
    res[k] = {str(n): {x: AH.score_clip(c, pr)[x] for x in ('tp', 'fp', 'fn')} for n, pr in out.items()}
    print(k, {n: len(v) for n, v in out.items()}, flush=True)
json.dump(res, open('ckpt/t_irule.json', 'w'))
S = {}
for k in res: S.setdefault(k[4:12], []).append(k)
def f1(ks, n): t = [sum(res[k][n][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
chosen = {s: max((str(p) for p in PL), key=lambda n: f1([k for s2 in S if s2 != s for k in S[s2]], n)) for s in S}
for k in res: res[k]['nested'] = res[k][chosen[k[4:12]]]
for s, ks in sorted(S.items()): print('session', s, len(ks), 'chosen', chosen[s], round(f1(ks, 'base'), 4), round(f1(ks, 'nested'), 4))
sess = sorted(S); rng = random.Random(0)
d = sorted(f1(sum((S[s] for s in dr), []), 'nested') - f1(sum((S[s] for s in dr), []), 'base') for dr in ([rng.choice(sess) for _ in sess] for _ in range(5000)))
ks = sorted(res); print(f'dev ({len(ks)} videos, {len(sess)} sessions): {f1(ks, "base"):.4f} -> {f1(ks, "nested"):.4f} session CI [{d[125]:+.4f}, {d[4875]:+.4f}]')
