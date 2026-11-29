import sys, subprocess, numpy as np, os
out = sys.argv[1]
H, W, T, fps = 1080, 1920, 90, 30
rng = np.random.default_rng(1)
yy, xx = np.mgrid[0:H, 0:W]
bg = (185 + 25*np.sin(xx/37.)*np.cos(yy/29.) + 25*(np.sin(xx/7.)>0.95)).astype(np.float32)   # walls/lines
bg = np.repeat(bg[..., None], 3, 2)
frames, pos = [], []
for t in range(T):
    f = bg + rng.normal(0, 3, bg.shape)                       # sensor noise
    x = 200 + 18*t; y = int(200 + 0.3*(t-45)**2)              # parabola, ~18-50 px/frame
    # blurred shuttle: 8 px wide, 20 px streak along motion
    for s in np.linspace(0, 1, 12):
        xs, ys = int(x - 18*s), int(y - (0.6*(t-45))*s)
        f[ys-4:ys+4, xs-4:xs+4] += (230 - f[ys-4:ys+4, xs-4:xs+4]) * 0.10
    frames.append(np.clip(f, 0, 255).astype(np.uint8)); pos.append((y, x))
raw = os.path.join(out, 'raw.rgb'); open(raw, 'wb').write(np.stack(frames).tobytes())
def decode(path):
    p = subprocess.run(['ffmpeg','-v','error','-i',path,'-f','rawvideo','-pix_fmt','rgb24','-'], capture_output=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W, 3).astype(np.float32)
def score(seq):
    med = np.median(seq, 0)
    d = np.abs(seq - med).sum(-1)
    # downscale diff to TrackNet res 512x288 by area averaging (factor 3.75 -> use 4x4 blocks approx on cropped)
    peak = np.mean([d[t, y-6:y+6, x-6:x+6].max() for t,(y,x) in enumerate(pos)])
    mask = np.ones(d.shape[1:], bool)
    bgp = np.quantile(np.stack([d[t][::4, ::4] for t in range(0, T, 10)]), 0.999)
    return peak, bgp
ref = np.stack(frames).astype(np.float32)
print('source       : shuttle peak |f-med| %.0f, bg p99.9 %.0f' % score(ref))
for codec, q in [('libx264', 18), ('libx264', 28), ('libx264', 35), ('libx264', 40), ('libx265', 28), ('libx265', 36)]:
    mp4 = os.path.join(out, f'{codec}_{q}.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i',raw,
                    '-c:v',codec,'-preset','faster','-crf',str(q),'-g','60','-pix_fmt','yuv420p','-x265-params','log-level=error', mp4] if codec=='libx265' else ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i',raw,'-c:v',codec,'-preset','faster','-crf',str(q),'-g','60','-pix_fmt','yuv420p', mp4], check=True)
    kbps = os.path.getsize(mp4)*8/ (T/fps) / 1000
    pk, bgp = score(decode(mp4))
    print(f'{codec} crf{q:>2}: {kbps:7.0f} kbps  shuttle peak |f-med| {pk:.0f}, bg p99.9 {bgp:.0f}')
