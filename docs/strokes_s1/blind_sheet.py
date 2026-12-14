"""blind_sheet.py: one review image per stroke row of ckpt/rows_v1.pkl, with NO model guess and NO previous label.
-> review/blind/<i>.jpg + review/blind/items.json (i, key, t, side, flight facts).

Layout (1440 px wide):
 top: 4 hitter close-ups at -0.20, -0.07, 0 (contact), +0.13 s (square, 2.2 x hitter box height, hitter box drawn);
 bottom: 2 wide views (players + flight): contact frame and the frame when the shuttle is next hit (or +1.5 s), both
 with the shuttle track from contact to that moment (red -> blue) and the hitter (white box) / receiver (green box).
 text: hit time, hitter side, shot number in the rally (from the labelled hits), time to previous / next labelled hit.
Hits = the label file's hits (status reviewed_*/unsure_hit) so 'next hit' is the labelled next contact."""
import sys, os, json, pickle, bisect
from pathlib import Path
import numpy as np, cv2, gzip
def jl(p):
    p = Path(p)
    return json.load(gzip.open(str(p) + '.gz', 'rt')) if not p.exists() and Path(str(p) + '.gz').exists() else json.load(open(p))
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1'); D = Path.home() / 'Desktop/RallyIQ'; RUNS = D / 'train_v11/inputs/new_runs'
OUT = S1 / os.environ.get('OUTDIR', 'review/blind'); OUT.mkdir(parents=True, exist_ok=True)
rows = pickle.load(open(S1 / os.environ.get('ROWS', 'ckpt/rows_v1.pkl'), 'rb'))['rows']
NEWONLY = os.environ.get('NEWONLY')
if NEWONLY:
    _old = {(r['key'], round(r['t'], 2)) for r in pickle.load(open(S1 / 'ckpt/rows_v1.pkl', 'rb'))['rows']}
    _skip = {i for i, r in enumerate(rows) if (r['key'], round(r['t'], 2)) in _old}
else:
    _skip = set()
lab = json.load(open(D / 'train_v11/labels/amateur_v11_eval.json'))['hits']
fresh_hits = json.load(open(D / 'train_v11/labels/fresh_d.json'))['hits']
HIT = ('reviewed_sure', 'reviewed_unsure', 'unsure_hit')
def hit_times(key):
    hs = lab.get(key) or fresh_hits.get(key) or []
    return sorted((h['t'], h.get('side'), h.get('hitter')) for h in hs if h.get('status') in HIT)
only = set(sys.argv[1:])
items = []; by = {}
for i, r in enumerate(rows):
    if i not in _skip: by.setdefault(r['key'], []).append(i)
for key, ix in by.items():
    if only and key not in only: continue
    d = RUNS / key; fps = float(jl(d / 'probe.json')['fps'])
    S = {p['frame']: (p['x'], p['y']) for p in jl(d / 'shuttle.json')['points']}
    PL = {f['frame']: f['players'] for f in jl(d / 'players.json')['frames']}; PLk = sorted(PL)
    def players_near(f):
        j = bisect.bisect_left(PLk, f); c = [PLk[q] for q in (j - 1, j) if 0 <= q < len(PLk)]
        b = min(c, key=lambda g: abs(g - f), default=None); return PL[b] if b is not None and abs(b - f) <= 4 else []
    def pbox(pid, f):
        for df in (0, -2, 2, -4, 4, -6, 6):
            for p in players_near(f + df):
                if p['player_id'] == pid: return p['bbox']
        return None
    HT = hit_times(key); tl = [h[0] for h in HT]
    cap = cv2.VideoCapture(str(d / 'source.mp4')); W, Hh = int(cap.get(3)), int(cap.get(4))
    pos = [0]; cache = {}
    def read_to(f):
        f = max(f, 0)
        if f < pos[0] or f - pos[0] > 400:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); pos[0] = f
        while pos[0] < f:
            cap.grab(); pos[0] += 1
        ok, im = cap.read(); pos[0] += 1
        return im if ok else np.zeros((Hh, W, 3), np.uint8)
    def grab(f):
        return cache[max(f, 0)].copy()
    ix = sorted(ix, key=lambda i: rows[i]['frame'])
    for i in ix:
        r = rows[i]; f0 = r['frame']; t0 = f0 / fps
        j = min(range(len(tl)), key=lambda q: abs(tl[q] - r['t'])) if tl else None
        prev_dt = next_dt = None; k = 0; nside = nhit = None
        if j is not None and abs(tl[j] - r['t']) < 0.35:
            if j > 0 and tl[j] - tl[j - 1] < 2.5: prev_dt = tl[j] - tl[j - 1]
            if j + 1 < len(tl) and tl[j + 1] - tl[j] < 3.0: next_dt = tl[j + 1] - tl[j]; nside, nhit = HT[j + 1][1], HT[j + 1][2]
            q = j
            while q > 0 and tl[q] - tl[q - 1] < 2.5: q -= 1
            k = j - q
        f1 = f0 + int(round((next_dt if next_dt else 1.5) * fps))
        hid = r.get('lab_hitter') or r['hitter']; hb = pbox(hid, f0)
        if hb is None and r['hitter']: hid = r['hitter']; hb = pbox(hid, f0)
        side = r.get('lab_side') or r.get('side') or '?'
        # receiver = a player on the other side near f1
        rb = None
        for p in players_near(f1):
            if p['player_id'] != hid and (p.get('side') != side or side == '?'):
                if nhit and p['player_id'] != nhit: continue
                rb = p['bbox']; break
        track = [(f, S[f]) for f in range(f0, f1 + 1) if f in S]
        cache.clear()
        for f in sorted({max(f0 + int(round(o * fps)), 0) for o in (-0.20, -0.07, 0.0, 0.13)} | {f0, f1}):
            cache[f] = read_to(f)
        # close-ups
        tops = []
        for o in (-0.20, -0.07, 0.0, 0.13):
            f = f0 + int(round(o * fps)); im = grab(f); b = pbox(hid, f) or hb
            if b is None: tops.append(np.zeros((360, 360, 3), np.uint8)); continue
            x0, y0, x1, y1 = b; h = max(y1 - y0, 40); s = 2.2 * h; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.2 * h
            for g in range(f - int(0.15 * fps), f + 1):
                if g in S: cv2.circle(im, (int(S[g][0]), int(S[g][1])), max(2, int(h / 60)), (0, 255, 255), -1)
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 1)
            M = np.float32([[360 / s, 0, -(cx - s / 2) * 360 / s], [0, 360 / s, -(cy - s / 2) * 360 / s]])
            p = cv2.warpAffine(im, M, (360, 360), flags=cv2.INTER_AREA)
            cv2.putText(p, f'{o:+.2f}s' if o else 'contact', (6, 24), 0, .7, (0, 0, 0), 4); cv2.putText(p, f'{o:+.2f}s' if o else 'contact', (6, 24), 0, .7, (255, 255, 255), 1)
            tops.append(p)
        # wide views
        xs, ys = [], []
        for b in (hb, rb):
            if b: xs += [b[0], b[2]]; ys += [b[1], b[3]]
        for _, (x, y) in track: xs.append(x); ys.append(y)
        if xs:
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w = min(W, max(640, (max(xs) - min(xs)) * 1.25, (max(ys) - min(ys)) * 1.25 * 16 / 9)); h = w * 9 / 16
            bx0 = int(min(max(cx - w / 2, 0), W - w)); by0 = int(min(max(cy - h / 2, 0), Hh - h)); box = (bx0, by0, int(bx0 + w), int(by0 + h))
        else: box = (0, 0, W, Hh)
        bots = []
        for f, title in ((f0, 'contact + flight'), (f1, 'next hit' if next_dt else '+1.5 s (no next hit)')):
            im = grab(f); n = max(len(track) - 1, 1)
            for q, (g, (x, y)) in enumerate(track):
                a = q / n; cv2.circle(im, (int(x), int(y)), 5, (int(255 * a), 0, int(255 * (1 - a))), -1)
            for b, col in ((hb, (255, 255, 255)), (rb, (0, 220, 0))):
                if b: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            x0, y0, x1, y1 = box; p = cv2.resize(im[y0:y1, x0:x1], (720, 405), interpolation=cv2.INTER_AREA)
            cv2.putText(p, title, (6, 26), 0, .8, (0, 0, 0), 4); cv2.putText(p, title, (6, 26), 0, .8, (255, 255, 255), 2); bots.append(p)
        txt = (f"item {i} | hitter: {side} player (white box) | shot #{k + 1} of the rally | "
               f"prev hit {'%.2fs before' % prev_dt if prev_dt else 'none (rally start?)'} | "
               f"next hit {'%.2fs later by %s player (green)' % (next_dt, nside or '?') if next_dt else 'none within 3s'}")
        bar = np.zeros((40, 1440, 3), np.uint8); cv2.putText(bar, txt, (8, 27), 0, .62, (255, 255, 255), 1)
        img = np.vstack([bar, np.hstack(tops), np.hstack(bots)])
        cv2.imwrite(str(OUT / f'{i}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        items.append({'i': i, 'key': key, 't': r['t'], 'side': side, 'shot_no': k + 1, 'prev_dt': prev_dt, 'next_dt': next_dt, 'g': r['g']})
    cap.release(); print(key, len(ix), flush=True)
p = OUT / 'items.json'
old = {it['i']: it for it in json.load(open(p))} if p.exists() else {}
old.update({it['i']: it for it in items}); json.dump(sorted(old.values(), key=lambda x: x['i']), open(p, 'w'), indent=0)
