"""Power / type-I simulation for comparing two hit detectors on clustered labels.

Generative model (per labelled video segment of ~H hits):
  rallies: size 1+Poisson(5) until H hits
  video:   base recall rA_v ~ N(0.80, 0.06);  true gain d_v = delta + tau * z_v
  rally:   gain d_r = d_v + sigma_r * z_r   (some rallies favour one model, e.g. hidden far player)
  hit:     multinomial over {both, A only, B only, none} with discordance psi:
           P(B only) = (psi + d_r)/2,  P(A only) = (psi - d_r)/2
  FPs:     A: shared + A-only, B: shared + B-only, Poisson, per-video gamma frailty;
           B precision = A precision + delta  -> F1 gain ~ delta.
Tests (alpha = 0.05, two-sided):
  mcnemar_hits : exact McNemar on all pooled hits (iid events, recall only)
  rally_flip   : sign-flip permutation over rallies, pooled F1 (conditional on these videos)
  video_t      : paired t-test on per-video F1 difference (needs >= 2 videos)
  video_flip   : sign-flip permutation over videos, pooled F1
"""
import itertools
import sys

import numpy as np
from scipy import stats

rng = np.random.default_rng(20261129)
H, PSI, SIGMA_R = 60, 0.20, 0.10
P_A, R_A = 0.80, 0.80


def sim_video(delta, tau):
    sizes = []
    while sum(sizes) < H:
        sizes.append(1 + rng.poisson(5))
    sizes = np.array(sizes)
    ra = np.clip(rng.normal(R_A, 0.06), 0.4, 0.95)
    dv = delta + tau * rng.normal()
    dr = dv + SIGMA_R * rng.normal(size=len(sizes))
    dr = np.clip(dr, -PSI, PSI)
    pb = (PSI + dr) / 2; pa = (PSI - dr) / 2
    pboth = np.clip(ra - pa, 0, 1); pnone = np.clip(1 - pboth - pa - pb, 0, 1)
    pv = np.stack([pboth, pa, pb, pnone], 1); pv /= pv.sum(1, keepdims=True)
    cnt = rng.multinomial(sizes, pv)               # rallies x 4
    tpA = cnt[:, 0] + cnt[:, 1]; tpB = cnt[:, 0] + cnt[:, 2]
    fnA = sizes - tpA; fnB = sizes - tpB
    # false positives: expected FP = TP*(1-P)/P, shared part 60% of the smaller one
    nh = sizes.astype(float)
    fpA_exp = R_A * nh * (1 - P_A) / P_A
    pB = P_A + delta
    fpB_exp = (R_A + delta) * nh * (1 - pB) / pB
    shared = 0.6 * np.minimum(fpA_exp, fpB_exp)
    frail = rng.gamma(4, 1 / 4)
    sh = rng.poisson(shared * frail)
    fpA = sh + rng.poisson((fpA_exp - shared) * frail)
    fpB = sh + rng.poisson((fpB_exp - shared) * frail)
    return np.stack([tpA, fpA, fnA, tpB, fpB, fnB, cnt[:, 1], cnt[:, 2]], 1).astype(float)


def f1(s):
    return 2 * s[..., 0] / np.maximum(1, 2 * s[..., 0] + s[..., 1] + s[..., 2])


def flip_p(rows, n_mc=2000):
    """two-sided sign-flip p for pooled F1(B)-F1(A); rows: clusters x 6"""
    k = len(rows)
    A, B = rows[:, :3], rows[:, 3:6]
    if k <= 12:
        F = np.array(list(itertools.product([0, 1], repeat=k)), float)
    else:
        F = rng.integers(0, 2, size=(n_mc, k)).astype(float)
    sA = F @ B + (1 - F) @ A; sB = F @ A + (1 - F) @ B
    d = f1(sB) - f1(sA)
    obs = f1(B.sum(0)) - f1(A.sum(0))
    ge = (np.abs(d) >= abs(obs) - 1e-12).sum()
    return ge / len(F) if k <= 12 else (ge + 1) / (len(F) + 1)


def run(V, delta, tau, sims):
    rej = {"mcnemar_hits": 0, "rally_flip": 0, "video_t": 0, "video_flip": 0}
    for _ in range(sims):
        vids = [sim_video(delta, tau) for _ in range(V)]
        allr = np.concatenate(vids)
        s = allr.sum(0)
        c_a, b_b = int(s[6]), int(s[7])          # A-only hits, B-only hits
        p_mc = stats.binomtest(min(c_a, b_b), c_a + b_b, 0.5).pvalue if c_a + b_b else 1.0
        rej["mcnemar_hits"] += p_mc < 0.05
        rej["rally_flip"] += flip_p(allr) < 0.05
        if V >= 2:
            per = np.array([f1(v.sum(0)[3:6]) - f1(v.sum(0)[:3]) for v in vids])
            if per.std(ddof=1) > 0:
                rej["video_t"] += stats.ttest_1samp(per, 0).pvalue < 0.05
            rej["video_flip"] += flip_p(np.array([v.sum(0)[:6] for v in vids])) < 0.05
    return {k: v / sims for k, v in rej.items()}


if __name__ == "__main__":
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    print(f"H={H} hits/video, psi={PSI}, sigma_rally={SIGMA_R}, base P=R={P_A}, sims={sims}")
    print("\n# Type I error (delta = 0)")
    for tau in (0.0, 0.06):
        for V in (1, 3, 6, 12):
            r = run(V, 0.0, tau, sims)
            print(f"tau={tau:.2f} V={V:2d} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()))
    print("\n# Power")
    for delta in (0.05, 0.10):
        for tau in (0.0, 0.03, 0.06):
            for V in (1, 2, 4, 6, 8, 12, 16, 24, 32):
                r = run(V, delta, tau, sims)
                print(f"delta={delta:.2f} tau={tau:.2f} V={V:2d} hits~{V*H:4d} " +
                      " ".join(f"{k}={v:.2f}" for k, v in r.items()))
