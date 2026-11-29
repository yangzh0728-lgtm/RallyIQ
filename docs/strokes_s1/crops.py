"""crops.py: hitter image crops around each labelled hit (rows of ckpt/rows_v1.pkl) -> ckpt/crops_v1/<i>.npz.

Per row: 7 frames at -200..+200 ms (67 ms steps) around the shot frame; crop = hitter box (labelled hitter id, else the
events hitter) from the nearest players.json frame, square, side = 1.5 x box height, centred 0.15 box heights above the
box centre (racket overhead), resized to 224. Missing hitter box -> zeros + flag. Resumable (skips existing files)."""
import sys, json, pickle, os, math
from pathlib import Path
import numpy as np, cv2, gzip
def jl(p):
    p = Path(p)
    return json.load(gzip.open(str(p) + '.gz', 'rt')) if not p.exists() and Path(str(p) + '.gz').exists() else json.load(open(p))
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1'); RUNS = Path.home() / 'Desktop/RallyIQ/train_v11/inputs/new_runs'
OUT = S1 / 'ckpt/crops_v1b'; OUT.mkdir(parents=True, exist_ok=True)
rows = pickle.load(open(S1 / 'ckpt/rows_v1.pkl', 'rb'))['rows']
OFFS = [-200, -133, -67, 0, 67, 133, 200]; SZ = 224
by = {}
for i, r in enumerate(rows): by.setdefault(r['key'], []).append(i)
for key, ix in by.items():
    todo = [i for i in ix if not (OUT / f'{i}.npz').exists()]
    if not todo: continue
    pl = jl(RUNS / key / 'players.json')
    boxes = {}
    for f in pl['frames']:
        for p in f['players']: boxes.setdefault(p['player_id'], {})[f['frame']] = p['bbox']
    cap = cv2.VideoCapture(str(RUNS / key / 'source.mp4')); fps = cap.get(cv2.CAP_PROP_FPS)
    for i in sorted(todo, key=lambda i: rows[i]['frame']):
        r = rows[i]; hid = r.get('lab_hitter') or r['hitter']
        fr = [r['frame'] + int(round(o / 1000 * fps)) for o in OFFS]
        bx = boxes.get(hid, {})
        if not any(abs(q - r['frame']) <= 6 for q in bx) and r['hitter'] in boxes: hid = r['hitter']; bx = boxes[hid]
        def box(f):
            if not bx: return None
            k = min(bx, key=lambda q: abs(q - f)); return bx[k] if abs(k - f) <= max(4, fps * 0.1) else None
        ims = np.zeros((len(OFFS), SZ, SZ, 3), np.uint8); ok = np.zeros(len(OFFS), bool)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr[0]); cur = fr[0]; want = dict(zip(fr, range(len(fr))))
        while cur <= fr[-1]:
            g, im = cap.read()
            if not g: break
            if cur in want:
                b = box(cur) or box(r['frame'])
                if b is not None:
                    x0, y0, x1, y1 = b; h = y1 - y0; s = 1.5 * h; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.15 * h
                    M = np.float32([[SZ / s, 0, -(cx - s / 2) * SZ / s], [0, SZ / s, -(cy - s / 2) * SZ / s]])
                    ims[want[cur]] = cv2.warpAffine(im, M, (SZ, SZ), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)[:, :, ::-1]
                    ok[want[cur]] = True
            cur += 1
        np.savez_compressed(OUT / f'{i}.npz', ims=ims, ok=ok, hid=str(hid))
    cap.release(); print(key, len(todo), 'crops', flush=True)
print('done')
