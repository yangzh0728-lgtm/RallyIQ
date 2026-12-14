"""k1.py: v14 K1 (PLAN.md). Candidate-generation grid with the bundled v3b scorer (LOVO) + nested dead-ball, own profile,
config chosen by nested leave-one-session-out; dev only, video and session bootstrap."""
import sys, json, random, itertools
sys.path[:0] = ['repo', 'repo/scripts']
import amateur_hits as AH
from pathlib import Path
from dataclasses import replace
from rallyiq.events.config import EventsConfig
from rallyiq.pipeline.profiles import config_from_env
INP = Path('inputs'); T = AH.load_truth(INP, Path('labels/own_dev_eval.json'))
L5 = Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser(); DD = Path('~/Desktop/RallyIQ/train_v7/ckpt/dead_lovo_aug').expanduser()
def pick(d, k): q = d / f'lovo_{k}.json'; return str(q if q.exists() else d / 'full.json')
ev = config_from_env(profile='own')['events']
G = list(itertools.product((35.0, 25.0), (1.8, 1.4), (280.0, 200.0))); name = lambda g: '%g_%g_%g' % g; BASE = name(G[0])
def one(k):
    c = AH.AmClip(k, AH.art_dir(INP, k), T[k]); base = replace(EventsConfig(), **{**ev, 'hit_scorer': pick(L5, k), 'dead_ball': pick(DD, k)})
    r = {}
    for g in G:
        s = AH.score_clip(c, c.predict_full(replace(base, min_turn_deg=g[0], speed_jump_ratio=g[1], min_hit_gap_ms=g[2])))
        r[name(g)] = {x: s[x] for x in ('tp', 'fp', 'fn')}
    print(k, {n: tuple(v.values()) for n, v in r.items()}, flush=True)
    return k, r
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(4) as pool: res = dict(pool.map(one, sorted(T), chunksize=1))
    json.dump(res, open('ckpt/t_k1.json', 'w'))
    def f1(ks, n): t = [sum(res[k][n][x] for k in ks) for x in ('tp', 'fp', 'fn')]; return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
    S = {}
    for k in res: S.setdefault(k[4:12], []).append(k)
    ks = sorted(res)
    for g in G: print('pooled', name(g), round(f1(ks, name(g)), 4))
    ch = {s: max((name(g) for g in G), key=lambda n: f1([k for s2 in S if s2 != s for k in S[s2]], n)) for s in S}
    for k in res: res[k]['nested'] = res[k][ch[k[4:12]]]
    for s in sorted(S): print('session', s, ch[s], round(f1(S[s], BASE), 4), round(f1(S[s], 'nested'), 4))
    rng = random.Random(0); dv = sorted(f1(b, 'nested') - f1(b, BASE) for b in ([rng.choice(ks) for _ in ks] for _ in range(5000)))
    sess = sorted(S); rng = random.Random(0)
    ds = sorted(f1(sum((S[s] for s in d), []), 'nested') - f1(sum((S[s] for s in d), []), BASE) for d in ([rng.choice(sess) for _ in sess] for _ in range(5000)))
    print(f'dev: v3b {f1(ks, BASE):.4f} -> K1 nested {f1(ks, "nested"):.4f}; video CI [{dv[125]:+.4f}, {dv[4875]:+.4f}]; session CI [{ds[125]:+.4f}, {ds[4875]:+.4f}]')
