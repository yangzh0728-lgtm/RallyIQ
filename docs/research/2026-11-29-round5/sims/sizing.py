"""Sizing numbers for the RallyIQ coach-report evaluation harness."""
import sys
import numpy as np
from scipy import stats
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))  # repo root
from rallyiq.report.coach.grounding import _matches

rng = np.random.default_rng(0)

# 1) coincidental-match rate of the current pooled tolerance check
def allowed_set(n_metrics=3, n_cats=8):
    nums = []
    for _ in range(n_metrics):
        nums += [float(rng.integers(5, 400)), float(np.round(rng.uniform(0, 100), 1))]  # n, value
    if n_cats:
        n = int(rng.integers(30, 300))
        counts = rng.multinomial(n, rng.dirichlet(np.ones(n_cats)))
        nums += [float(x) for x in counts] + [100.0 * x / n for x in counts] + [float(n), float(n_cats)]
    return nums
for nm, nc in [(1, 0), (2, 4), (3, 8), (4, 12)]:
    hits = []
    for _ in range(400):
        A = allowed_set(nm, nc)
        xs = rng.integers(4, 101, 200)  # a wrong integer the model invents (4..100; <=3 is skipped anyway)
        hits.append(np.mean([_matches(float(x), A) for x in xs]))
    print(f"evidence: {nm} metrics + {nc}-cat distribution -> |allowed|~{len(A)}; P(random wrong int 4..100 passes) = {np.mean(hits):.2f}")

# 2) CI half-width for a claim-level unsupported rate with clustering (claims nested in reports)
def halfwidth(p, n_reports, claims_per_report, icc):
    n = n_reports * claims_per_report
    deff = 1 + (claims_per_report - 1) * icc
    return 1.96 * np.sqrt(p * (1 - p) / (n / deff))
print("\nclaim-level unsupported-rate 95% CI half-width (p=0.10, ICC=0.15):")
for R in (20, 40, 60, 100):
    for k in (8, 12):
        print(f"  {R:3d} reports x {k:2d} claims = {R*k:4d} claims -> +/-{halfwidth(0.10, R, k, 0.15):.3f}")

# 3) paired comparison prompt/model A vs B on the same stats JSON (McNemar on report-level 'has any unsupported claim')
def mcnemar_power(n, p10, p01, alpha=0.05, sims=4000):
    hit = 0
    for _ in range(sims):
        u = rng.random(n)
        b = np.sum(u < p10); c_ = np.sum((u >= p10) & (u < p10 + p01))
        if b + c_ == 0:
            continue
        p = stats.binomtest(int(b), int(b + c_), 0.5).pvalue
        hit += p < alpha
    return hit / sims
print("\nMcNemar power, report-level 'any unsupported claim', A fails & B ok = 25%, B fails & A ok = 8%:")
for n in (30, 50, 80, 120):
    print(f"  n={n:3d} paired reports -> power {mcnemar_power(n, 0.25, 0.08):.2f}")

# 4) judge-vs-human agreement: CI on Cohen's kappa by bootstrap, binary 'supported' labels, prevalence of 'unsupported' 15%
def kappa(a, b):
    po = np.mean(a == b); pa = np.mean(a); pb = np.mean(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)
def sim_kappa_ci(n, sens=0.85, spec=0.95, prev=0.15, B=1000):
    truth = rng.random(n) < prev
    judge = np.where(truth, rng.random(n) < sens, rng.random(n) > spec)
    k = kappa(truth.astype(int), judge.astype(int))
    bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        bs.append(kappa(truth[i].astype(int), judge[i].astype(int)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return k, lo, hi
print("\nJudge vs human (sens 0.85, spec 0.95, unsupported prevalence 15%): kappa and 95% bootstrap CI")
for n in (100, 200, 400, 800):
    ks = [sim_kappa_ci(n) for _ in range(30)]
    k = np.mean([x[0] for x in ks]); w = np.mean([x[2] - x[1] for x in ks]) / 2
    print(f"  n={n:3d} claims -> kappa~{k:.2f} +/-{w:.2f}")

# 5) number of unsupported claims needed to estimate judge recall (sensitivity) to +/-0.08
for prev in (0.10, 0.15):
    need_pos = int(np.ceil(1.96**2 * 0.85 * 0.15 / 0.08**2))
    print(f"\nrecall +/-0.08 at recall 0.85 needs {need_pos} unsupported claims -> {int(np.ceil(need_pos/prev))} total claims at prevalence {prev}")
