"""For given videos: hits found with base cands but missed with ft2 cands; track density around them."""
import os,sys,json,warnings; warnings.filterwarnings('ignore')
os.environ['RTREPO']='/Volumes/T7/RallyIQ_training/shuttle_v12/repo'
sys.path.insert(0,'/Users/mac/Desktop/RallyIQ/train_v5/scripts')
import rt
from pathlib import Path
from dataclasses import replace
import amateur_hits as AH
from rallyiq.events.config import EventsConfig
from rallyiq.events.adapters import shuttle_from_contract
from rallyiq.perception.shuttle import stage as S
from rallyiq.perception.shuttle.flight3d import geometry_for
INP=Path('~/Desktop/RallyIQ/train_v11/inputs').expanduser(); TR=AH.load_truth(INP,Path('~/Desktop/RallyIQ/train_v10/labels/amateur_v6.json').expanduser())
LOVO=Path('~/Desktop/RallyIQ/train_v4/ckpt/lovo_B5').expanduser()
def run(k,cd):
    art=INP/'new_runs'/k; c=rt.Ctx(k,str(art),cd+f'/{k}.json'); c.cands={f:[x for x in v if x[2]>=.3] for f,v in c.cands.items()}
    o=S.CourtOwnership(c.pl,c.meta.fps,c.meta.width,geometry_for(c.cal,c.meta.width,c.meta.height,c.meta.fps)); c.own=o
    tr,_=c.run(peak=.3); clip=AH.AmClip(k,art,TR[k]); clip.shuttle=shuttle_from_contract(tr)
    lp=LOVO/f'lovo_{k}.json'; ev=replace(EventsConfig(),**{**AH.AMATEUR_BASE,'hit_scorer':str(lp if lp.exists() else LOVO/'full.json')})
    return clip.predict_full(ev),{p.frame:(p.x,p.y,p.confidence,p.source) for p in tr.points},c.meta.fps,clip
for k in sys.argv[1:]:
    pb,Pb,fps,clip=run(k,'/Users/mac/Desktop/RallyIQ/train_v5/inputs/cands'); p2,P2,_,_=run(k,'/Volumes/T7/RallyIQ_training/shuttle_v12/ckpt/cands_ft2_t30')
    for g in clip.truth['labels']:
        if g['kind']!='pos' or not clip.in_window(g['t']): continue
        hb=any(abs(p['t']-g['t'])<=AH.TOL_S for p in pb); h2=any(abs(p['t']-g['t'])<=AH.TOL_S for p in p2)
        if hb and not h2:
            f=round(g['t']*fps); w=range(f-int(.3*fps),f+int(.3*fps))
            nb=sum(x in Pb for x in w); n2=sum(x in P2 for x in w)
            d=[ (x,Pb.get(x),P2.get(x)) for x in range(f-6,f+7,2)]
            print(k,'t=%.2f'%g['t'],'pts base',nb,'ft2',n2,' near:',[(x-f,(None if a is None else (int(a[0]),int(a[1]))),(None if b is None else (int(b[0]),int(b[1])))) for x,a,b in d])
            near2=[p for p in p2 if abs(p['t']-g['t'])<1]; print('    ft2 preds within 1s:',[round(p['t']-g['t'],2) for p in near2])
