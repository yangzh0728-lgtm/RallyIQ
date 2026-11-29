import sys, time, numpy as np
sys.path.insert(0, sys.argv[1])
from flicker import synth_flicker, row_gain_deflicker
rng = np.random.default_rng(0)
H, W, T = 288, 512, 30
yy, xx = np.mgrid[0:H, 0:W]
bg = 0.35 + 0.25 * np.sin(xx / 23.0)[..., None] * np.cos(yy / 17.0)[..., None] + 0.05 * rng.standard_normal((H, W, 1))
bg = np.clip(np.repeat(bg, 3, 2) * np.array([1.0, 0.95, 0.9]), 0, 1).astype(np.float32)
clean = np.repeat(bg[None], T, 0).copy()
pos = [(60 + 2 * t, 40 + 7 * t) for t in range(T)]
for t, (y, x) in enumerate(pos):
    clean[t, y:y+3, x:x+3] = 1.0
def stats(seq):
    m = np.median(seq, 0)
    d = np.abs(seq - m).mean(-1)                      # T,H,W
    blob = np.mean([d[t, y:y+3, x:x+3].mean() for t, (y, x) in enumerate(pos)])
    mask = np.ones_like(d, bool)
    for t, (y, x) in enumerate(pos): mask[t, y-2:y+5, x-2:x+5] = False
    bgres = d[mask]
    return bgres.mean(), np.quantile(bgres, 0.999), blob
for fps, fm, exp in [(30, 50, 2.0), (25, 50, 2.0), (30, 50, 10.0), (60, 50, 1.0), (30, 60, 2.0)]:
    fl = synth_flicker(clean, fps=fps, f_mains=fm, readout_ms=20, exposure_ms=exp, k=0.5, rng=rng)
    med = np.median(fl, 0)
    t0 = time.time()
    cor = np.stack([row_gain_deflicker(fl[t], med) for t in range(T)])
    dt = (time.time() - t0) / T * 1000
    a, b, c = stats(fl); a2, b2, c2 = stats(cor)
    print(f"fps={fps} mains={fm}Hz exp={exp}ms | bg residual mean/p99.9: flicker {a:.4f}/{b:.3f} -> deflicker {a2:.4f}/{b2:.3f} | blob diff {c:.3f} -> {c2:.3f} | {dt:.1f} ms/frame (numpy, 512x288)")
a, b, c = stats(clean); print(f"clean reference: bg residual {a:.4f}/{b:.3f} blob {c:.3f}")
