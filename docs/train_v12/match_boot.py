"""match_boot.py FILE.json ARM_A ARM_B: per-match bootstrap with multiplicity (a match drawn twice counts twice; audit item 4).
The v10/v11 scripts used `if v['match'] in ms`, which counts a repeated match once (CIs ~22% too narrow)."""
import sys, json, random
from collections import Counter
import numpy as np
d = json.load(open(sys.argv[1])); A, B = sys.argv[2], sys.argv[3]
if 'r3' in d and 'fb' in d:  # kf_fb.json: arms are top-level, counts under 'seq'
    R = {k: {'r3': d['r3'][k]['seq'], 'fb': d['fb'][k]['seq'], 'match': d['r3'][k]['match']} for k in d['r3']}
else: R = d
by = {}
for v in R.values(): by.setdefault(v['match'], []).append(v)
M = sorted(by)
def F(c): return 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)
def Fm(arm, draw):
    cnt = Counter(draw); return F(sum(np.array(v[arm]) * n for m, n in cnt.items() for v in by[m]))
rng = random.Random(0); ds = sorted(Fm(B, s) - Fm(A, s) for s in ([rng.choice(M) for _ in M] for _ in range(5000)))
print(f'{sys.argv[1]}: matches {len(M)} {A} {Fm(A, M):.4f} {B} {Fm(B, M):.4f} diff {Fm(B, M) - Fm(A, M):+.4f} CI [{ds[125]:+.4f}, {ds[4875]:+.4f}]')
