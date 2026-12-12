"""whyuncov.py: for each labelled player not covered by base tracks, was it a tracker candidate (score), and slot state."""
import sys,os,json,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
from covmetric import iou
from rallyiq.perception.players import tracker as TK
OV={a.split("=")[0]:json.loads(a.split("=")[1]) for a in sys.argv[1:] if "=" in a}; KEYS=[a for a in sys.argv[1:] if "=" not in a] or base.DEV
L=json.load(open(f'{base.PL}/labels/id_labels.json'))
for k in KEYS:
    want={r['frame']:r for r in L if r['key']==k}; seen={}
    orig=TK.PlayerTracker.update
    def upd(self,frame,candidates,calibrated,net_y_px=None):
        if frame in want and self.doubles:
            seen[frame]=([(c.det.bbox.tolist(),round(float(c.player_score),2),None if c.foot_court is None else np.round(c.foot_court,2).tolist(), round(float(c.det.score),2)) for c in candidates],
                         [(s.player_id,None if s.pos is None else np.round(s.pos,2).tolist(),s.missed(frame)) for s in self.slots])
        return orig(self,frame,candidates,calibrated,net_y_px)
    TK.PlayerTracker.update=upd
    t,_=base.run_tracking(k,**OV); TK.PlayerTracker.update=orig
    T={f['frame']:f['players'] for f in json.loads(t.model_dump_json())['frames']}
    for fr,r in sorted(want.items()):
        tp=T.get(fr,[])
        for p in r['players']:
            bx=[p['bbox']]+p.get('alt',[])
            if any(iou(q['bbox'],b)>=.5 for q in tp for b in bx): continue
            cands,slots=seen.get(fr,([],[]))
            cm=[c for c in cands if any(iou(c[0],b)>=.5 for b in bx)]
            print(k[-7:],fr,p['half'],'det',[int(v) for v in p['bbox']],'cand' if cm else 'NOT-CAND',cm[0][1:] if cm else '', '| slots',slots,'| tracked',[(q['player_id'],[int(v) for v in q['bbox']]) for q in tp])
