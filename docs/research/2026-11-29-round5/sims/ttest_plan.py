import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import power_sim as P
from statsmodels.stats.power import TTestPower
for H in (60, 120, 240):
    P.H = H
    for tau in (0.0, 0.03, 0.06):
        d = []
        for _ in range(3000):
            v = P.sim_video(0.05, tau).sum(0)
            d.append(P.f1(v[3:6]) - P.f1(v[:3]))
        sd = np.std(d, ddof=1)
        n = TTestPower().solve_power(effect_size=0.05 / sd, alpha=0.05, power=0.8)
        n10 = TTestPower().solve_power(effect_size=0.10 / sd, alpha=0.05, power=0.8)
        print(f"H={H:3d} tau={tau:.2f}  sd(per-video dF1)={sd:.3f}  videos for d=.05: {np.ceil(n):.0f} ({np.ceil(n)*H:.0f} hits)   d=.10: {np.ceil(n10):.0f} ({np.ceil(n10)*H:.0f} hits)")
