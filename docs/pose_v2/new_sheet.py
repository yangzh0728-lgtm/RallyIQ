"""pose-v2 P1 visual check: far-player feet tiles on split 'new'; green = RTMPose-m halpe26 (PR #94), red = old BlazePose.
ankle circle, heel square, toe triangle; heel-toe line. usage: new_sheet.py OUT.jpg N SEED"""
import json, sys, random, cv2, numpy as np
P = '/Volumes/T7/RallyIQ_training/pose_v1'
out, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
clips = [c for c in json.load(open(P + '/clips.json')) if c['split'] == 'new']
rng = random.Random(seed); tiles = []
IX = {'rtmpose-m-h26': dict(ank=(15, 16), heel=(24, 25), toe=(20, 21)), 'blazepose': dict(ank=(0, 1), heel=(2, 3), toe=(4, 5))}
COL = {'rtmpose-m-h26': (0, 220, 0), 'blazepose': (0, 0, 255)}
picks = []
for c in clips:
    pl = json.load(open(f"{P}/players_cache_dummy.json")) if False else None
    A = json.load(open(f"{P}/clips/rtmpose-m-h26/{c['video']}_{c['rally_id']}.json"))['frames']
    B = json.load(open(f"{P}/clips/blazepose/{c['video']}_{c['rally_id']}.json"))['frames']
    fr = sorted(set(A) & set(B), key=int)
    cand = [(f, pid) for f in fr for pid in A[f] if pid in B[f]]
    if not cand: continue
    # far player = smaller box
    def h(f, pid): k = np.asarray(A[f][pid], float); return k[:, 1].max() - k[:, 1].min()
    cand = [x for x in cand if h(*x) < np.median([h(*y) for y in cand])]
    for x in rng.sample(cand, min(1, len(cand))): picks.append((c, x[0], x[1], A, B))
rng.shuffle(picks)
for c, f, pid, A, B in picks[:N]:
    cap = cv2.VideoCapture(c['vid_dir'] + '/source.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
    if not ok: continue
    kk = np.asarray(A[f][pid], float); x0, y0, x1, y1 = int(kk[:, 0].min()), int(kk[:, 1].min()), int(kk[:, 0].max()), int(kk[:, 1].max()); hgt = y1 - y0
    for m, D in (('blazepose', B), ('rtmpose-m-h26', A)):
        k = np.asarray(D[f][pid], float); ix = IX[m]
        for j in range(2):
            a, he, to = k[ix['ank'][j]], k[ix['heel'][j]], k[ix['toe'][j]]
            cv2.circle(img, (int(a[0]), int(a[1])), 3, COL[m], -1 if j == 0 else 1)
            cv2.rectangle(img, (int(he[0]) - 2, int(he[1]) - 2), (int(he[0]) + 2, int(he[1]) + 2), COL[m], 1)
            cv2.line(img, (int(he[0]), int(he[1])), (int(to[0]), int(to[1])), COL[m], 1)
            cv2.drawMarker(img, (int(to[0]), int(to[1])), COL[m], cv2.MARKER_TRIANGLE_UP, 6, 1)
    cy = y1 - hgt // 6; s = max(hgt // 4, 40)
    crop = img[max(cy - s, 0):cy + s, max((x0 + x1) // 2 - s, 0):(x0 + x1) // 2 + s]
    crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC)
    cv2.putText(crop, f"{c['video'][4:]} f{f} h{hgt}px", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
    tiles.append(crop)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(len(picks), 'tiles', len(tiles))
