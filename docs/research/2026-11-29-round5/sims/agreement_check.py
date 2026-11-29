import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import smalleval_lib as L
nan = np.nan
# Krippendorff (2011) "Computing Krippendorff's alpha-reliability", nominal example: alpha = 0.743
d = np.array([
 [1,2,3,3,2,1,4,1,2,nan,nan,nan],
 [1,2,3,3,2,2,4,1,2,5,nan,3],
 [nan,3,3,3,2,3,4,2,2,5,1,nan],
 [1,2,3,3,2,4,4,1,2,5,1,nan]])
print("alpha nominal (expect 0.743):", round(L.krippendorff_alpha_nominal(d), 3))
# two annotators of hit times (ms), tolerance 100 ms
rng = np.random.default_rng(1)
truth = np.cumsum(rng.uniform(600, 1400, 60))
a1 = truth + rng.normal(0, 15, 60)
keep = rng.random(60) > 0.05
a2 = (truth + rng.normal(0, 25, 60))[keep]
a2 = np.sort(np.concatenate([a2, truth[:3] + 400]))  # 3 spurious extra marks
print(L.positive_specific_agreement(a1, a2, tol=100))
# time-bin alpha (bins of 2*tol) for comparison
edges = np.arange(0, truth.max() + 1000, 200)
b1 = np.histogram(a1, edges)[0] > 0; b2 = np.histogram(a2, edges)[0] > 0
print("bin alpha:", round(L.krippendorff_alpha_nominal(np.vstack([b1, b2]).astype(float)), 3), "bins:", len(b1))
# hitter-side agreement on matched hits (nominal alpha) and statsmodels Cohen kappa cross-check
s1 = rng.integers(0, 2, 55); s2 = s1.copy(); s2[:4] = 1 - s2[:4]
print("side alpha:", round(L.krippendorff_alpha_nominal(np.vstack([s1, s2]).astype(float)), 3))
from statsmodels.stats.inter_rater import cohens_kappa
tab = np.histogram2d(s1, s2, bins=2)[0]
print("side Cohen kappa (statsmodels):", round(cohens_kappa(tab).kappa, 3))
# greedy vs optimal matching corner case
gt=[0,90]; pr=[60,150]
print("optimal matches:", L.match_events(gt, pr, tol=100))
