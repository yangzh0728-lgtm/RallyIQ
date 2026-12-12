"""Run a pose model on every tracked player box over selected rallies (resumable).
usage: run_clips.py MODEL SPLIT   -> /Volumes/T7/RallyIQ_training/pose_v1/clips/<MODEL>/<video>_<rally>.json
Output per frame: {frame: {player_id: {'kp': [[x,y,c]...] (model's own format), 'bbox': ...}}}"""
import json, os, sys, time, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.expanduser('~/Desktop/RallyIQ/pose_v1/repo'))
ROOT = '/Volumes/T7/RallyIQ_training/pose_v1'
model, split = sys.argv[1], sys.argv[2]
clips = [c for c in json.load(open(ROOT + '/clips.json')) if c['split'] == split]
os.makedirs(f'{ROOT}/clips/{model}', exist_ok=True)
W = ROOT + '/weights'
PATHS = {'rtmpose-m-h26': 'rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605',
         'rtmpose-m384-h26': 'rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605',
         'rtmpose-l-h26': 'rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605',
         'rtmpose-x-h26': 'rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606',
         'rtmw-x': 'rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122'}
FLIP = model.endswith('-flip'); base = model[:-5] if FLIP else model
if model == 'blazepose':
    from rallyiq.perception.feet.model import FootLandmarker
    fl = FootLandmarker(os.path.expanduser('~/RallyIQ-feet/weights/feet.tflite'), threads=2)
    def infer(img, boxes):
        return [fl(img, b).reshape(-1, 3) for b in boxes]  # rows: ankL ankR heelL heelR toeL toeR
else:
    from topdown import TopDown
    import glob as _g
    d = [x for x in _g.glob(os.path.join(W, PATHS[base], '**', 'end2end.onnx'), recursive=True) if '/._' not in x][0]
    td = TopDown(d, threads=1, provider='coreml', flip=FLIP)
    infer = td
pcache = {}
for c in clips:
    out = f"{ROOT}/clips/{model}/{c['video']}_{c['rally_id']}.json"
    if os.path.exists(out): continue
    if c['vid_dir'] not in pcache:
        pcache.clear(); pcache[c['vid_dir']] = json.load(open(c['vid_dir'] + '/artifacts/players.json'))
    P = pcache[c['vid_dir']]
    byf = {f['frame']: f for f in P['frames'] if c['f0'] <= f['frame'] <= c['f1']}
    cap = cv2.VideoCapture(c['vid_dir'] + '/source.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, c['f0'])
    res = {}; t0 = time.time(); n = 0
    for fr in range(c['f0'], c['f1'] + 1):
        if not cap.grab(): break
        f = byf.get(fr)
        if not f: continue
        ps = [p for p in f['players'] if not p.get('interpolated')]
        if not ps: continue
        ok, img = cap.retrieve()
        if not ok: continue
        kps = infer(img, [p['bbox'] for p in ps]); n += len(ps)
        res[fr] = {p['player_id']: [[round(float(v), 2) for v in row] for row in np.asarray(k)] for p, k in zip(ps, kps)}
    json.dump({'model': model, 'clip': c, 'frames': res}, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    print(model, c['video'], c['rally_id'], n, 'crops', round((time.time() - t0) / max(n, 1) * 1000), 'ms/crop', flush=True)
print('done', model, split)
