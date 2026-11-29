"""Small-sample evaluation helpers for temporal event spotting (hits).

Only numpy + scipy (BSD-3) are required; statsmodels (BSD-3) is used for
cross-checks when available. No GPL/AGPL dependencies.

Data model
----------
Every labelled hit and every unmatched prediction becomes one *item* that
belongs to a cluster (rally, and rally belongs to a video). For two systems A
and B evaluated on the same labels, each cluster is summarised as a row

    [tpA, fpA, fnA, tpB, fpB, fnB]

and every interval / test below resamples or permutes *rows* (clusters),
never individual events.
"""
from __future__ import annotations

import itertools
import math
from typing import Iterable, Sequence

import numpy as np
from scipy import optimize, stats

Z95 = stats.norm.ppf(0.975)


# ------------------------------------------------------------------ matching
def match_events(gt_t: Sequence[float], pred_t: Sequence[float], tol: float,
                 gt_lab: Sequence | None = None, pred_lab: Sequence | None = None):
    """Optimal one-to-one matching within +-tol (same unit as times).

    Maximises the number of matches first, then minimises total |dt|
    (linear_sum_assignment with a large cost for infeasible pairs). Optional
    labels (e.g. hitter side) must agree for a pair to be feasible.
    Returns list of (i_gt, j_pred, dt).
    """
    g = np.asarray(gt_t, float); p = np.asarray(pred_t, float)
    if g.size == 0 or p.size == 0:
        return []
    dt = p[None, :] - g[:, None]
    ok = np.abs(dt) <= tol
    if gt_lab is not None and pred_lab is not None:
        gl = np.asarray(gt_lab, object)[:, None]; pl = np.asarray(pred_lab, object)[None, :]
        ok &= (gl == pl) | (gl == None)  # noqa: E711  (unlabelled GT side matches anything)
    big = 1e6 * (tol + 1.0)
    cost = np.where(ok, np.abs(dt), big)
    r, c = optimize.linear_sum_assignment(cost)
    return [(int(i), int(j), float(dt[i, j])) for i, j in zip(r, c) if ok[i, j]]


def prf(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = tp / (tp + fp); r = tp / (tp + fn); f = 2 * tp / (2 * tp + fp + fn)
    return p, r, f


# ------------------------------------------------------------ iid intervals
def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval (same as statsmodels proportion_confint(method='wilson'))."""
    if n == 0:
        return (0.0, 1.0)
    z = stats.norm.ppf(0.5 + conf / 2); ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def f1_ci_wilson_indirect(tp: int, fp: int, fn: int, conf: float = 0.95):
    """Lam, Gopal & Qian (arXiv 2309.14621) 'Wilson indirect' F1 interval.

    F* = TP/(TP+FP+FN) is a proportion over nu = TP+FP+FN items; take its
    Wilson interval and map through F1 = 2F*/(1+F*). Works without TN, so it
    fits event spotting. Assumes items are independent (no clustering).
    """
    nu = tp + fp + fn
    lo, hi = wilson(tp, nu, conf)
    t = lambda v: 2 * v / (1 + v)  # noqa: E731
    return t(lo), t(hi)


# ------------------------------------------------------------ paired, iid
def mcnemar_exact(b: int, c: int) -> dict:
    """Exact (binomial) McNemar on discordant counts b (only A right), c (only B right)."""
    n = b + c
    p = stats.binomtest(min(b, c), n, 0.5).pvalue if n else 1.0
    # mid-p: less conservative, recommended by Fagerland et al. 2013
    k = min(b, c)
    midp = min(1.0, 2 * (stats.binom.cdf(k, n, 0.5) - 0.5 * stats.binom.pmf(k, n, 0.5))) if n else 1.0
    return {"b": b, "c": c, "p_exact": float(p), "p_midp": float(midp)}


def paired_diff_wald(b: int, c: int, n: int, conf: float = 0.95):
    """CI for the paired difference in proportions (b-c)/n (Wald, for orientation only)."""
    z = stats.norm.ppf(0.5 + conf / 2)
    d = (b - c) / n
    se = math.sqrt(b + c - (b - c) ** 2 / n) / n
    return d, (d - z * se, d + z * se)


# ------------------------------------------------------- clustered methods
def _pooled_f1(rows: np.ndarray):
    s = rows.sum(axis=0)
    fa = 2 * s[0] / max(1.0, 2 * s[0] + s[1] + s[2])
    fb = 2 * s[3] / max(1.0, 2 * s[3] + s[4] + s[5])
    return fa, fb


def _pooled_recall(rows: np.ndarray):
    s = rows.sum(axis=0)
    return s[0] / max(1.0, s[0] + s[2]), s[3] / max(1.0, s[3] + s[5])


def cluster_bootstrap(rows: np.ndarray, metric: str = "f1", n_resamples: int = 9999,
                      method: str = "BCa", seed: int = 0):
    """CI for metric(A), metric(B) and metric(B)-metric(A), resampling clusters.

    Uses scipy.stats.bootstrap on the vector of cluster indices so the BCa
    jackknife is also leave-one-cluster-out.
    """
    rows = np.asarray(rows, float)
    fn = _pooled_f1 if metric == "f1" else _pooled_recall
    idx = np.arange(len(rows))
    out = {}
    for name, stat in {
        "A": lambda i: fn(rows[i.astype(int)])[0],
        "B": lambda i: fn(rows[i.astype(int)])[1],
        "B-A": lambda i: (lambda ab: ab[1] - ab[0])(fn(rows[i.astype(int)])),
    }.items():
        res = stats.bootstrap((idx,), stat, vectorized=False, n_resamples=n_resamples,
                              method=method, random_state=np.random.default_rng(seed))
        out[name] = (float(stat(idx)), float(res.confidence_interval.low), float(res.confidence_interval.high))
    return out


def sign_flip_test(rows: np.ndarray, metric: str = "f1", n_mc: int = 20000, seed: int = 0) -> float:
    """Cluster-level paired permutation test (approximate randomisation).

    Under H0 (A and B exchangeable) swapping A<->B inside a cluster leaves the
    distribution unchanged. Statistic: pooled metric(B) - metric(A). Exact
    enumeration for <= 16 clusters, Monte Carlo otherwise. Two-sided p.
    """
    rows = np.asarray(rows, float)
    fn = _pooled_f1 if metric == "f1" else _pooled_recall
    obs = (lambda ab: ab[1] - ab[0])(fn(rows))
    R = len(rows)
    swapped = rows[:, [3, 4, 5, 0, 1, 2]]
    if R <= 16:
        flips = np.array(list(itertools.product([0, 1], repeat=R)), bool)
    else:
        flips = np.random.default_rng(seed).integers(0, 2, size=(n_mc, R)).astype(bool)
    cnt = 0
    for f in flips:
        r = np.where(f[:, None], swapped, rows)
        d = (lambda ab: ab[1] - ab[0])(fn(r))
        cnt += abs(d) >= abs(obs) - 1e-12
    return float(cnt / len(flips)) if R <= 16 else float((cnt + 1) / (len(flips) + 1))


# ------------------------------------------------------------ sample size
def connor_pairs_needed(delta: float, psi: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Connor (1987, Biometrics 43:207-211): paired items needed for McNemar.

    delta = difference in proportions (e.g. recall), psi = discordance rate
    (share of labelled hits found by exactly one of the two systems).
    """
    za = stats.norm.ppf(1 - alpha / 2); zb = stats.norm.ppf(power)
    n = (za * math.sqrt(psi) + zb * math.sqrt(psi - delta ** 2)) ** 2 / delta ** 2
    return math.ceil(n)


def design_effect(mean_cluster_size: float, icc: float) -> float:
    return 1 + (mean_cluster_size - 1) * icc


# ------------------------------------------------------------- agreement
def positive_specific_agreement(ann1: Sequence[float], ann2: Sequence[float], tol: float):
    """Agreement between two annotators' event lists when negatives are undefined.

    = F1 of one annotator against the other (symmetric). Hripcsak & Rothschild
    2005 (JAMIA 12:296) show kappa -> this F-measure as negatives grow.
    """
    m = match_events(ann1, ann2, tol)
    a = 2 * len(m) / max(1, len(ann1) + len(ann2))
    off = np.array([d for _, _, d in m])
    return {"psa": a, "matched": len(m), "n1": len(ann1), "n2": len(ann2),
            "offset_mean": float(off.mean()) if off.size else None,
            "offset_sd": float(off.std(ddof=1)) if off.size > 1 else None}


def krippendorff_alpha_nominal(data: np.ndarray) -> float:
    """Krippendorff's alpha, nominal level. data: coders x units, np.nan = missing.

    Own implementation (the PyPI package `krippendorff` is GPL-3.0).
    """
    data = np.asarray(data, float)
    vals = np.unique(data[~np.isnan(data)])
    idx = {v: i for i, v in enumerate(vals)}
    K = len(vals)
    o = np.zeros((K, K))
    for u in range(data.shape[1]):
        col = data[:, u]; col = col[~np.isnan(col)]
        m = len(col)
        if m < 2:
            continue
        for a, b in itertools.permutations(range(m), 2):
            o[idx[col[a]], idx[col[b]]] += 1.0 / (m - 1)
    nc = o.sum(axis=1); n = nc.sum()
    do = o.sum() - np.trace(o)
    de = (np.outer(nc, nc).sum() - (nc ** 2).sum()) / (n - 1)
    return float(1 - do / de) if de > 0 else float("nan")
