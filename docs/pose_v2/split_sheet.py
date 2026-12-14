"""pose-v2 S: split-step check. For singles dev+test clips, every judged opponent hit -> (player, timing, offset) from Footwork
with the PR #94 feet model. Samples up to N detected + N 'none' cases (seed), renders the judged player's lower body at
-0.4..+0.4 s every 0.1 s (9 frames, opponent hit at the centre frame, marked). Writes sheets + a key json (hidden from the
judge until labels are written). usage: split_sheet.py OUTDIR N SEED"""
import json, os, sys, copy, random, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.expanduser('~/Desktop/RallyIQ/pose_v1/repo'))
import eval_clips as E
from rallyiq.contracts import PlayerTracks, EventsResult, CourtCalibration, FootLandmarks
from rallyiq.footwork.analyze import Footwork
out, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(out, exist_ok=True)
SPLITS = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('dev', 'test')
NNONE = int(sys.argv[5]) if len(sys.argv) > 5 else N
M = 'rtmpose-m-h26'; ROOT = E.ROOT
clips = [c for c in json.load(open(ROOT + '/clips.json')) if c['split'] in SPLITS]
items = []
for c in clips:
    d = c['vid_dir'] + '/artifacts'
    P = json.load(open(d + '/players.json')); ev = EventsResult.model_validate(json.load(open(d + '/events.json')))
    cal = CourtCalibration.model_validate(json.load(open(d + '/calibration.json'))); fps = json.load(open(d + '/probe.json'))['fps']
    frames = copy.deepcopy([f for f in P['frames'] if c['f0'] <= f['frame'] <= c['f1']])
    K = E.load_clip(M, c)
    for f in frames:
        got = K.get(f['frame'], {})
        for p in f['players']:
            k = got.get(p['player_id'])
            if k is not None:
                for jj, kk in zip((15, 16), (15, 16)): p['keypoints'][jj] = [k[kk][0], k[kk][1], min(1.0, k[kk][2])]
    if len({p['player_id'] for f in frames for p in f['players']}) > 2: continue  # singles only (shot-linked measures)
    pt = PlayerTracks.model_validate({**{k: v for k, v in P.items() if k != 'frames'}, 'frames': frames})
    ff = [{'frame': fr, 't_ms': int(fr * 1000 / fps), 'players': [{'player_id': pid, 'track_id': 0, 'ankle': [k[15], k[16]], 'heel': [k[24], k[25]], 'toe': [k[20], k[21]]} for pid, k in ps.items()]} for fr, ps in sorted(K.items())]
    fw = Footwork(ev, pt, cal, fps, FootLandmarks.model_validate({'video_id': P['video_id'], 'model': M, 'frames': ff}))
    shots = {s.shot_id: s for s in ev.shots}
    byf = {f['frame']: {p['player_id']: p['bbox'] for p in f['players']} for f in frames}
    for sid, (pid, timing, ms) in fw.split_judgements().items():
        s = shots[sid]; fr = int(round(s.t_ms / 1000 * fps))
        if not (c['f0'] + 12 <= fr <= c['f1'] - 12): continue
        items.append({'video': c['video'], 'vid_dir': c['vid_dir'], 'frame': fr, 'fps': fps, 'pid': pid, 'timing': timing, 'ms': ms,
                      'boxes': {str(f2): byf.get(f2, {}).get(pid) for f2 in range(fr - 13, fr + 14)}})
rng = random.Random(seed); det = [i for i in items if i['timing'] != 'none']; non = [i for i in items if i['timing'] == 'none']
print(len(items), 'judged hits', len(det), 'with split step', len(non), 'none')
S = rng.sample(det, min(N, len(det))) + rng.sample(non, min(NNONE, len(non))); rng.shuffle(S)
key = []
for n, it in enumerate(S):
    cap = cv2.VideoCapture(it['vid_dir'] + '/source.mp4'); row = []
    bs = [b for b in it['boxes'].values() if b]
    if not bs: continue
    x0 = min(b[0] for b in bs); x1 = max(b[2] for b in bs); y0 = min(b[1] for b in bs); y1 = max(b[3] for b in bs)
    h = y1 - y0; ya = int(y0 + 0.45 * h); yb = int(y1 + 0.08 * h); xa = int(x0 - 0.15 * (x1 - x0)); xb = int(x1 + 0.15 * (x1 - x0))
    for k, dt in enumerate(np.arange(-0.4, 0.41, 0.1)):
        f = int(round(it['frame'] + dt * it['fps'])); cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
        crop = img[max(ya, 0):yb, max(xa, 0):xb] if ok else np.zeros((200, 120, 3), np.uint8)
        crop = cv2.resize(crop, (int(200 * crop.shape[1] / max(crop.shape[0], 1)), 200))
        crop = cv2.copyMakeBorder(crop, 18, 0, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 255) if abs(dt) < 1e-6 else (40, 40, 40))
        cv2.putText(crop, f'{dt:+.1f}', (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1); row.append(crop)
    hh = max(r.shape[0] for r in row); strip = np.hstack([cv2.copyMakeBorder(r, 0, hh - r.shape[0], 0, 0, cv2.BORDER_CONSTANT) for r in row])
    cv2.putText(strip, f'#{n}', (strip.shape[1] - 40, 13), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
    cv2.imwrite(f'{out}/s{n:02d}.jpg', strip, [cv2.IMWRITE_JPEG_QUALITY, 85])
    key.append({'n': n, 'video': it['video'], 'frame': it['frame'], 'pid': it['pid'], 'timing': it['timing'], 'ms': it['ms']})
json.dump(key, open(f'{out}/KEY_hidden.json', 'w'), indent=0); print(len(key), 'strips')
