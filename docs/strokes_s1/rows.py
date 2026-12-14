"""rows.py: stroke rows for every typed own label, built with the production code of this branch.

For each video: events = segment_events with the own batch settings (AMATEUR_BASE) on the train_v11 pipeline run
(inputs/new_runs/<key>), then per labelled hit (matched to the nearest shot within 0.3 s):
X (court_v2 features), V (strokes_v3 video model probs), own residual features (rise/fall/oh), first flag,
production probabilities with the bundled residual (court x video x residual), and raw shot info (frame, hitter id,
side, fps) for later pose / image models.
Groups: 'own' = labels/amateur_v11_eval.json (17 videos), 'fresh' = train_v8 fresh_strokes (test only).
-> ckpt/rows_v1.pkl"""
import sys, json, math, pickle, os
from dataclasses import replace
from pathlib import Path
import numpy as np
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1'); R = S1 / 'repo'; sys.path[:0] = [str(R), str(R / 'scripts')]
import amateur_hits as AH
from rallyiq.contracts import PlayerTracks, ShuttleTrack, CourtCalibration
from rallyiq.events.adapters import calibration_segments, events_to_contract, poses_from_contract, shuttle_from_contract
from rallyiq.events.config import EventsConfig
from rallyiq.events.pipeline import off_court_views, segment_events
from rallyiq.strokes import court as CM
from rallyiq.strokes.classify import StrokesConfig
from rallyiq.strokes.features import shot_features
from rallyiq.strokes.detail import get_model as get_attrs
from rallyiq.strokes.learned import BUNDLED, make_model_fn as video_model

D = Path.home() / 'Desktop/RallyIQ'
RUNS = D / 'train_v11/inputs/new_runs'
court = CM.get_model(); attrs = get_attrs(); vid = video_model(BUNDLED); resid = CM.get_residual()
C = court.classes
cfg = replace(EventsConfig(), **AH.AMATEUR_BASE)

labels = json.load(open(D / 'train_v11/labels/amateur_v11_eval.json'))['hits']
todo = {k: ('own', [dict(t=h['t'], y=h['stroke'], sure=bool(h.get('stroke_sure')), lab_side=h.get('side'), lab_hitter=h.get('hitter'))
                    for h in hs if h.get('status') in ('reviewed_sure', 'reviewed_unsure') and h.get('stroke')]) for k, hs in labels.items()}
items = json.load(open(D / 'train_v8/ckpt/stroke_items.json')); flab = {}
for l in open(D / 'train_v8/labels/fresh_strokes.txt'):
    if l[0].isdigit():
        n, s, sure, _ = [x.strip() for x in l.split('|', 3)]; flab[int(n)] = (s, sure == 'true')
for i, it in enumerate(items):
    s, sure = flab[i]
    if s in C:
        todo.setdefault(it['k'], ('fresh', []))[1].append(dict(t=it['t'], y=s, sure=sure, lab_side=it.get('side'), n=i))

rows = []; allshots = {}
for key, (g, lab) in todo.items():
    lab = [h for h in lab if h['y'] in C]
    if not lab: continue
    d = RUNS / key
    probe = json.loads(AH.read_json(d, 'probe')); fps = float(probe['fps'])
    sh = ShuttleTrack.model_validate_json(AH.read_json(d, 'shuttle')); pl = PlayerTracks.model_validate_json(AH.read_json(d, 'players'))
    cj = AH.read_json(d, 'calibration'); cal = CourtCalibration.model_validate_json(cj) if cj else None
    off = off_court_views(calibration_segments(cal), cfg.court_view_min_share) if cfg.mask_off_court_views else []
    rallies = segment_events(shuttle_from_contract(sh), poses_from_contract(pl), cfg, video_end_ms=float(probe['duration_ms']), off_court=off)
    ev = events_to_contract(probe['video_id'], rallies, pl.match_format)
    feats = shot_features(ev, sh, pl, fps, StrokesConfig().features)
    high = CM.contact_high(ev, sh, pl, feats, fps, attrs)
    ids, X, rids = CM.video_features(ev, high, court.depth_q)
    pv = vid(ev, sh, pl, feats) if vid else {}
    V = np.asarray([[pv.get(i, {}).get(c, 0.0) for c in C] if i in pv else [math.nan] * len(C) for i in ids])
    P = court.proba(X); have = ~np.isnan(V[:, 0]); G = P.copy()
    G[have] = np.sqrt(np.clip(P[have], 1e-6, None) * np.clip(V[have], 1e-6, None)); G /= G.sum(1, keepdims=True)
    own = CM.own_shot_features(ev, sh, pl, fps); fi = CM.FEATURES.index('first')
    Z = np.asarray([resid.z(own.get(i, {}), float(X[k, fi])) for k, i in enumerate(ids)])
    Pp = resid.apply(G, Z)
    shots = {s.shot_id: s for s in ev.shots}; t = {i: shots[i].t_ms / 1000 for i in ids}
    allshots[key] = {'ids': ids, 'frame': [shots[i].frame for i in ids], 't': [shots[i].t_ms / 1000 for i in ids],
                     'hitter': [shots[i].hitter for i in ids], 'side': [getattr(shots[i], 'side', None) for i in ids],
                     'rally': [str(r) if r is not None else None for r in rids], 'X': X, 'V': V, 'G': G, 'P_prod': Pp, 'Z': Z,
                     'fps': fps, 'n_frames': int(probe.get('frame_count') or 0)}
    used = set(); n = 0
    for h in sorted(lab, key=lambda h: h['t']):
        c = [j for j, i in enumerate(ids) if j not in used and abs(t[i] - h['t']) <= 0.3]
        if not c: continue
        j = min(c, key=lambda j: abs(t[ids[j]] - h['t'])); used.add(j); n += 1
        s = shots[ids[j]]
        rows.append({'j': j, 'g': g, 'key': key, **h, 'shot_id': s.shot_id, 'frame': s.frame, 't_shot': s.t_ms / 1000, 'fps': fps,
                     'hitter': s.hitter, 'side': getattr(s, 'side', None), 'rally_id': rids[j],
                     'X': X[j].tolist(), 'V': V[j].tolist(), 'G': G[j].tolist(), 'P_prod': Pp[j].tolist(), **own.get(ids[j], {})})
    print(key, g, len(lab), 'typed,', n, 'matched', flush=True)
pickle.dump({'rows': rows, 'classes': C, 'shots': allshots}, open(S1 / 'ckpt/rows_v2.pkl', 'wb'))
for g in ('own', 'fresh'):
    rr = [r for r in rows if r['g'] == g]; su = [r for r in rr if r['sure']]
    acc = lambda q: np.mean([C[int(np.argmax(r['P_prod']))] == r['y'] for r in q]) if q else float('nan')
    print(g, len(rr), 'rows', len(su), 'trusted | production (bundled residual) acc all %.3f trusted %.3f' % (acc(rr), acc(su)))
