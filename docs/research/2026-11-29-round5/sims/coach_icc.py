"""How precise is a 2-coach Likert study? Simulate ICC(2,1)-style agreement via quadratic-weighted kappa on 1..5 scores."""
import numpy as np
rng = np.random.default_rng(1)
def qwk(a, b, k=5):
    O = np.zeros((k, k));
    for x, y in zip(a, b): O[x-1, y-1] += 1
    W = np.array([[(i-j)**2 for j in range(k)] for i in range(k)]) / (k-1)**2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W*O).sum() / (W*E).sum()
def sim(n, rho=0.6, B=800):
    z = rng.normal(size=n)
    r = lambda: np.clip(np.round(3 + 1.0*(np.sqrt(rho)*z + np.sqrt(1-rho)*rng.normal(size=n))), 1, 5).astype(int)
    a, b = r(), r()
    k = qwk(a, b); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n); bs.append(qwk(a[i], b[i]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return k, (hi-lo)/2
for n in (20, 30, 50, 80):
    r = [sim(n) for _ in range(40)]
    print(f"2 coaches x {n} reports, true reliability 0.6: QWK~{np.mean([x[0] for x in r]):.2f} +/-{np.mean([x[1] for x in r]):.2f}")
# paired difference detectable: two report versions rated by the same coach, sd of within-item diff ~0.9 Likert points
from scipy import stats
for n in (20, 30, 50):
    d = stats.t.ppf(0.975, n-1) * 0.9 / np.sqrt(n) + stats.t.ppf(0.8, n-1) * 0.9 / np.sqrt(n)
    print(f"paired A/B on {n} reports: minimum detectable mean difference (80% power) ~{d:.2f} Likert points")
