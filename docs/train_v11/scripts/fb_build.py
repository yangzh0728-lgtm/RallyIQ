"""fb_build.py [--plan-only] [--limit N]: FineBadminton-20K training clips (PLAN.md F). Resumable (index.json).
Eligible matches: player pair not equal to any ShuttleSet match pair. Up to 2 windows per match of whole rallies <= 40 s,
starting at the rallies 1/3 and 2/3 into the annotations. Clips cut from the local videos, labels in learn_hits format,
pipeline as build_train_set.py (players stride 2). Output /Volumes/T7/RallyIQ_training/cache/finebadminton/."""
import sys, json, glob, re, subprocess, time
from pathlib import Path
R = Path('~/Desktop/RallyIQ/train_v11/repo').expanduser(); sys.path[:0] = [str(R), str(R / 'scripts')]
FB = Path('/Volumes/T7/datasets/FineBadminton'); OUT = Path('/Volumes/T7/RallyIQ_training/cache/finebadminton')
SSDIR = Path('~/Desktop/RallyIQ/train_v4/inputs/shuttleset_set').expanduser()
def sur(name):
    t = [w.lower() for w in re.split(r'[^A-Za-z]+', name) if w]
    return t
def key_pair(a, b): return frozenset([frozenset(sur(a)), frozenset(sur(b))])
SSP = []
for d in SSDIR.iterdir():
    if d.is_dir(): SSP.append(set(w.lower() for w in re.split(r'[^A-Za-z]+', d.name) if w))
def overlaps(p1, p2):
    a, b = set(sur(p1)), set(sur(p2))
    return any(len(a & s) >= 2 and len(b & s) >= 2 for s in SSP) or not a or not b
plan = []
for p in sorted(FB.glob('finebadminton-20K/*.json')):
    if p.name.startswith('._'): continue
    D = json.load(open(p)); vid = D[0]['video'] if D else None
    from collections import Counter
    pl = [x for x, _ in Counter(h['player'] for r in D for h in r['hitting']).most_common(2)]
    if len(pl) < 2 or overlaps(*pl): continue
    D = sorted(D, key=lambda r: r['start_frame']); fps = D[0]['fps']
    for q in (1 / 3, 2 / 3):
        i0 = int(len(D) * q); win = []
        for r in D[i0:]:
            if win and (r['end_frame'] - win[0]['start_frame']) / fps > 40: break
            win.append(r)
        if not win: continue
        cid = f"fb{p.name[:4]}_{int(q * 3)}"
        plan.append({'id': cid, 'video': vid, 'fps': fps, 'match': p.name[:4], 'players': pl, 'rallies': win})
print(len(plan), 'clips from', len({x['match'] for x in plan}), 'eligible matches;',
      sum(len(h['hitting']) for x in plan for h in x['rallies']), 'hits', flush=True)
if '--plan-only' in sys.argv: sys.exit(0)
import real_run
from rallyiq.store import Store
from evaluation import schema
lim = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else 0
for d in ('clips', 'labels', 'preds'): (OUT / d).mkdir(parents=True, exist_ok=True)
ip = OUT / 'index.json'; index = json.loads(ip.read_text()) if ip.exists() else {}
store = Store(OUT / 'data'); n = 0
for it in plan:
    cid = it['id']
    if index.get(cid, {}).get('state') == 'succeeded': continue
    if lim and n >= lim: break
    n += 1; fps = it['fps']; r0, r1 = it['rallies'][0]['start_frame'] / fps - 1.0, it['rallies'][-1]['end_frame'] / fps + 1.0
    clip = OUT / 'clips' / f'{cid}.mp4'
    if not clip.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{r0:.3f}', '-i', str(FB / 'videos' / it['video']),
                        '-t', f'{r1 - r0:.3f}', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', str(clip)], check=True)
    hits = [{'t_ms': round(h['start_frame'] / fps * 1000), 'side': {'bottom': 'near', 'top': 'far'}.get(h['Foundational Actions Level'].get('hitter')),
             'player': None} for r in it['rallies'] for h in r['hitting']]
    doc = {'schema_version': 1, 'clip_id': cid, 'kind': 'label', 'status': 'reviewed', 'video': {'width': 1280, 'height': 720, 'fps': fps},
           'range_ms': [round(r0 * 1000), round(r1 * 1000)], 'hits': hits, 'court': [],
           'rallies': [{'start_ms': round(r['start_frame'] / fps * 1000), 'end_ms': round(r['end_frame'] / fps * 1000)} for r in it['rallies']],
           'source': 'FineBadminton-20K (iLearn-Lab, HF; dataset card licence apache-2.0)', 'split': 'train'}
    (OUT / 'labels' / f'{cid}.json').write_text(json.dumps(doc))
    print(f'=== {cid} {it["video"]} {r1 - r0:.0f}s {len(hits)} hits', flush=True)
    r = real_run.run_clip(store, clip, {'players_stride': 2}, OUT / 'preds', None)
    index[cid] = {'match_id': 'fb' + it['match'], 'video': it['video'], 'window': [round(r0, 3), round(r1, 3)], 'hits': len(hits),
                  'fps': fps, 'label_fps': fps, 'state': r['state'], 'error': r['error'], 'artifacts': r['artifacts'], 'wall_s': r['wall_s']}
    ip.write_text(json.dumps(index, indent=1)); print(cid, r['state'], r['wall_s'], flush=True)
open(OUT / 'FB_DONE', 'w').write('done') if all(index.get(x['id'], {}).get('state') == 'succeeded' for x in plan) else None
print('FB_BUILD_DONE', sum(1 for v in index.values() if v.get('state') == 'succeeded'), flush=True)
