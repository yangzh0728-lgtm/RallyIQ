"""Worked example: rules 47/58 vs learned 34/58 hits on one video (DJI_0009).

Only the marginal counts are known, so the paired table is bounded:
both-found k must satisfy 47 + 34 - k <= 58  ->  k in [23, 34].
Rally membership is unknown, so two allocations are simulated.
FP counts (rules 13, learned 7) are HYPOTHETICAL placeholders.
"""
import sys
import numpy as np
from scipy import stats

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import smalleval_lib as L  # noqa: E402

N, RULES, LEARN = 58, 47, 34
FP_RULES, FP_LEARN = 13, 7          # hypothetical
RALLY_SIZES = [3, 4, 4, 5, 5, 6, 6, 7, 8, 10]   # 10 rallies, 58 hits (assumed)
assert sum(RALLY_SIZES) == N

print("== 1. Marginal Wilson 95% CIs (recall, iid hits)")
for name, k in [("rules", RULES), ("learned", LEARN)]:
    lo, hi = L.wilson(k, N)
    ci_sp = stats.binomtest(k, N).proportion_ci(confidence_level=0.95, method="wilson")
    print(f"  {name:8s} {k}/{N} = {k/N:.3f}  Wilson [{lo:.3f}, {hi:.3f}]  scipy [{ci_sp.low:.3f}, {ci_sp.high:.3f}]")
try:
    from statsmodels.stats.proportion import proportion_confint
    from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
    print("  statsmodels wilson rules:", np.round(proportion_confint(RULES, N, method="wilson"), 3),
          " learned:", np.round(proportion_confint(LEARN, N, method="wilson"), 3))
except ImportError:
    sm_mcnemar = None

print("\n== 2. Paired McNemar over all tables consistent with the margins")
print("  both  rules_only(b) learned_only(c) neither  p_exact   p_midp   d=(b-c)/n  Wald95%")
for k in range(23, 35):
    b, c = RULES - k, LEARN - k
    nn = N - k - b - c
    r = L.mcnemar_exact(b, c)
    d, (lo, hi) = L.paired_diff_wald(b, c, N)
    extra = ""
    if sm_mcnemar is not None and k in (23, 34):
        extra = f"  statsmodels exact p={sm_mcnemar([[k, b], [c, nn]], exact=True).pvalue:.2e}"
    print(f"  {k:4d}  {b:12d} {c:15d} {nn:7d}  {r['p_exact']:.2e}  {r['p_midp']:.2e}  {d:.3f}  [{lo:.3f}, {hi:.3f}]{extra}")

print("\n== 3. F1 with hypothetical FP counts, Wilson-indirect CI (iid)")
for name, tp, fp in [("rules", RULES, FP_RULES), ("learned", LEARN, FP_LEARN)]:
    fn = N - tp
    p, r, f = L.prf(tp, fp, fn)
    lo, hi = L.f1_ci_wilson_indirect(tp, fp, fn)
    print(f"  {name:8s} TP={tp} FP={fp} FN={fn}  P={p:.3f} R={r:.3f} F1={f:.3f}  95% [{lo:.3f}, {hi:.3f}]")


def make_rows(k, alloc, rng):
    """Build per-rally rows [tpA,fpA,fnA,tpB,fpB,fnB]; A = learned, B = rules."""
    b, c = RULES - k, LEARN - k          # b: rules only, c: learned only
    nn = N - k - b - c
    outcome = np.array(["both"] * k + ["B"] * b + ["A"] * c + ["none"] * nn)
    rally_of = np.repeat(np.arange(len(RALLY_SIZES)), RALLY_SIZES)
    if alloc == "spread":
        outcome = rng.permutation(outcome)
    else:  # concentrated: rules-only hits fill the biggest rallies first
        order = np.argsort(-np.array(RALLY_SIZES), kind="stable")
        slots = np.concatenate([np.where(rally_of == r)[0] for r in order])
        rest = rng.permutation(np.array(["both"] * k + ["A"] * c + ["none"] * nn))
        out = np.empty(N, dtype=object)
        out[slots[:b]] = "B"; out[slots[b:]] = rest
        outcome = out
    R = len(RALLY_SIZES)
    rows = np.zeros((R, 6))
    for o, r in zip(outcome, rally_of):
        a_hit = o in ("both", "A"); b_hit = o in ("both", "B")
        rows[r, 0 if a_hit else 2] += 1
        rows[r, 3 if b_hit else 5] += 1
    rows[:, 1] += np.bincount(rng.integers(0, R, FP_LEARN), minlength=R)
    rows[:, 4] += np.bincount(rng.integers(0, R, FP_RULES), minlength=R)
    return rows


print("\n== 4. Rally-clustered tests (10 assumed rallies)")
rng = np.random.default_rng(7)
for k in (23, 34):
    for alloc in ("spread", "concentrated"):
        reps = 40 if alloc == "spread" else 1
        p_rec, p_f1, ci_rec, ci_f1 = [], [], [], []
        for _ in range(reps):
            rows = make_rows(k, alloc, rng)
            p_rec.append(L.sign_flip_test(rows, "recall"))
            p_f1.append(L.sign_flip_test(rows, "f1"))
            if len(ci_rec) < 3:
                br = L.cluster_bootstrap(rows, "recall", n_resamples=1999)["B-A"]
                bf = L.cluster_bootstrap(rows, "f1", n_resamples=1999)["B-A"]
                ci_rec.append(br); ci_f1.append(bf)
        print(f"  both={k} alloc={alloc:12s} sign-flip p(recall) median={np.median(p_rec):.4f} max={max(p_rec):.4f} | "
              f"p(F1) median={np.median(p_f1):.4f} max={max(p_f1):.4f}")
        br = ci_rec[0]; bf = ci_f1[0]
        print(f"      cluster-bootstrap BCa dRecall={br[0]:.3f} [{br[1]:.3f}, {br[2]:.3f}]   dF1={bf[0]:.3f} [{bf[1]:.3f}, {bf[2]:.3f}]")

print("\n== 5. Sample size (Connor 1987) for paired recall difference, alpha=.05, power=.8")
print("  psi = share of hits found by exactly one model (DJI_0009 observed: 13/58=0.22 .. 35/58=0.60)")
for delta in (0.05, 0.10):
    row = []
    for psi in (0.10, 0.15, 0.20, 0.30):
        n = L.connor_pairs_needed(delta, psi)
        row.append(f"psi={psi:.2f}: {n:5d} hits")
    print(f"  delta={delta:.2f}  " + "  ".join(row))
print("  x design effect 1+(m-1)*ICC for direction clustering in rallies (m~6):",
      {icc: round(L.design_effect(6, icc), 2) for icc in (0.05, 0.1, 0.2)})
