import numpy as np

def synth_flicker(frames, fps, f_mains=50.0, readout_ms=20.0, exposure_ms=2.0,
                  k=1.0, wave="abs_cos", duty=0.7, phi0=None, rng=None, n_sub=8):
    """frames: T,H,W,3 float32 in [0,1]. Rolling-shutter mains flicker (BurstDeflicker-style
    Retinex model I = I_clean * (1 + (L/mean(L) - 1)/(k+1))), integrated over the exposure."""
    rng = np.random.default_rng() if rng is None else rng
    T, H, W, _ = frames.shape
    phi0 = rng.uniform(0, 2 * np.pi) if phi0 is None else phi0
    t_row = readout_ms / 1000.0 / H
    sub = (np.arange(n_sub) + 0.5) / n_sub * exposure_ms / 1000.0
    out = np.empty_like(frames)
    for t in range(T):
        tt = t / fps + np.arange(H)[:, None] * t_row + sub[None, :]          # H, n_sub
        ph = 2 * np.pi * f_mains * tt + phi0
        if wave == "abs_cos":            # full-wave rectified (fluorescent / cheap LED driver)
            L, Lbar = np.abs(np.cos(ph)), 2 / np.pi
        else:                             # PWM at 2*f_mains
            L, Lbar = ((ph / np.pi) % 1.0 < duty).astype(np.float32), duty
        coef = 1 + (L.mean(1) / Lbar - 1) / (k + 1)                           # H
        out[t] = np.clip(frames[t] * coef[:, None, None], 0, 1)
    return out

def row_gain_deflicker(frame, bg, smooth=15, lo=0.03, hi=0.95):
    """Divide each row (per channel) by the robust median ratio frame/bg along that row."""
    eps = 1e-4
    ratio = (frame + eps) / (bg + eps)
    valid = (bg > lo) & (bg < hi) & (frame < hi)
    ratio = np.where(valid, ratio, np.nan)
    g = np.nanmedian(ratio, axis=1)                                           # H,3
    g = np.where(np.isnan(g), np.nanmedian(g, axis=0, keepdims=True), g)
    if smooth > 1:
        ker = np.ones(smooth) / smooth
        pad = smooth // 2
        g = np.stack([np.convolve(np.pad(g[:, c], pad, mode="edge"), ker, "valid") for c in range(3)], 1)
    return np.clip(frame / g[:, None, :], 0, 1)
