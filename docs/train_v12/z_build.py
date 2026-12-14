"""z_build.py: PLAN v12 amendment 2, Z. 300 of the 800 labelled AICUP 2023 train clips (Zenodo 14677727, CC BY 4.0; seed 11)
through the same pipeline as the ShuttleSet clips (players stride 2). Labels: HitFrame = contact frame; side near if
HitterLocationY > DefenderLocationY. Resumable. Output /Volumes/T7/RallyIQ_training/cache/aicup/ (index.json, labels/)."""
import sys, json, csv, random, glob, os
from pathlib import Path
R = Path('~/Desktop/RallyIQ/train_v11/repo').expanduser(); sys.path[:0] = [str(R), str(R / 'scripts')]
SRC = Path('/Volumes/T7/RallyIQ_training/datasets/zenodo_14677727_hit_event/x/datasets/part1/train'); OUT = Path('/Volumes/T7/RallyIQ_training/cache/aicup')
ids = sorted(p.name for p in SRC.iterdir() if p.is_dir() and not p.name.startswith('._'))
pick = sorted(random.Random(11).sample(ids, 300))
import real_run
from rallyiq.store import Store
for d in ('labels', 'preds'): (OUT / d).mkdir(parents=True, exist_ok=True)
ip = OUT / 'index.json'; index = json.loads(ip.read_text()) if ip.exists() else {}
store = Store(OUT / 'data')
for i in pick:
    cid = f'ac{i}'
    if index.get(cid, {}).get('state') == 'succeeded': continue
    clip = SRC / i / f'{i}.mp4'; rows = [r for r in csv.DictReader(open(next(p for p in (SRC / i).glob('*.csv') if not p.name.startswith('._'))))]
    import cv2; cap = cv2.VideoCapture(str(clip)); fps = cap.get(5) or 30.0; n = int(cap.get(7)); cap.release()
    hits = [{'t_ms': round(int(r['HitFrame']) / fps * 1000), 'side': 'near' if float(r['HitterLocationY']) > float(r['DefenderLocationY']) else 'far', 'player': None} for r in rows]
    doc = {'schema_version': 1, 'clip_id': cid, 'kind': 'label', 'status': 'reviewed', 'video': {'width': 1280, 'height': 720, 'fps': fps},
           'range_ms': [0, round(n / fps * 1000)], 'hits': hits, 'court': [], 'rallies': [{'start_ms': 0, 'end_ms': round(n / fps * 1000)}],
           'source': 'Zenodo 14677727 (AICUP 2023 train), CC BY 4.0', 'split': 'train'}
    (OUT / 'labels' / f'{cid}.json').write_text(json.dumps(doc))
    r = real_run.run_clip(store, clip, {'players_stride': 2}, OUT / 'preds', None)
    index[cid] = {'match_id': 'ac' + i, 'video': str(clip), 'window': [0, n / fps], 'hits': len(hits), 'fps': fps, 'label_fps': fps,
                  'state': r['state'], 'error': r['error'], 'artifacts': r['artifacts'], 'wall_s': r['wall_s']}
    ip.write_text(json.dumps(index, indent=1)); print(cid, r['state'], r['wall_s'], flush=True)
if all(index.get(f'ac{i}', {}).get('state') == 'succeeded' for i in pick): (OUT / 'Z_DONE').write_text('done')
print('Z_BUILD_DONE', sum(1 for v in index.values() if v.get('state') == 'succeeded'), flush=True)
