"""hiteval.py NAME [--keys a,b] : end-to-end events on re-tracked players tracks/NAME/<key>.json.
Shuttle is re-tracked with the new players (production order), events = EventsConfig + AMATEUR_BASE + LOVO v3b scorer
(train_v4/ckpt/lovo_B5, full.json for keys outside it). Writes ckpt/hits_NAME.json:
 per key: preds [{t,hitter,side}], hit counts (tp/fp/fn on amateur_v6 / v11 labels), hitter attribution vs box truth."""
import os,sys,json,argparse,shutil
sys.path.insert(0,os.path.dirname(__file__)); import base
from pathlib import Path
from dataclasses import replace
from multiprocessing import Pool
sys.path.insert(0,os.path.join(os.environ['RTREPO'],'scripts'))
import amateur_hits as AH
from rallyiq.events.config import EventsConfig
from rallyiq.events.adapters import shuttle_from_contract
from covmetric import iou
INP=Path(base.rt.H)/'train_v11/inputs'; LOVO=Path(base.rt.H)/'train_v4/ckpt/lovo_B5'
LAB={**{k:Path(base.rt.H)/'train_v10/labels/amateur_v6.json' for k in base.DEV},**{k:Path('/Volumes/T7/RallyIQ_training/train_v11/labels/v11_new.json') for k in base.HELD}}
def hitter_truth(k):
    """[{t,frame,bbox}] : dev = train_v6 hitter_px (boxes); held-out = v11 hits whose hitter id is sure, box from the v11 run;
    HELD2 = Claude-labelled hitter boxes at predicted hit times (labels/hitter_new.json)."""
    if k in base.HELD2:
        P=f'{base.PL}/labels/hitter_new.json'
        return [r for r in json.load(open(P)).get(k,[]) if r['sure']] if os.path.exists(P) else []
    TR=json.load(open(f'{base.rt.H}/train_v6/labels/hitter_px.json'))
    if k in TR: return [r for r in TR[k] if r['bbox'] is not None]
    P=json.load(open(f'{base.art(k)}/players.json')); fps=base.meta(k).fps
    F={f['frame']:{p['player_id']:p['bbox'] for p in f['players'] if not p.get('interpolated')} for f in P['frames']}
    out=[]
    for h in base.V11['hits'][k]:
        if h['status'] not in ('reviewed_sure','reviewed_unsure') or not h.get('hitter') or not h.get('hitter_sure'): continue
        f0=int(round(h['t']*fps))//2*2
        for e in (0,-2,2,-4,4):
            b=F.get(f0+e,{}).get(h['hitter'])
            if b: out.append({'t':h['t'],'frame':f0+e,'bbox':b,'side':h.get('side')}); break
    return out
def attribution(k,tracks,preds,fps):
    PB={f['frame']:[p for p in f['players'] if not p.get('interpolated')] for f in tracks['frames']}
    c={'n':0,'tracked':0,'matched':0,'ok':0,'wrong':0,'untracked_matched':0}; errs=[]
    for r in hitter_truth(k):
        c['n']+=1; tp=None
        for e in (0,-2,2):
            best=max(PB.get(r['frame']+e,[]),key=lambda p:iou(p['bbox'],r['bbox']),default=None)
            if best is not None and iou(best['bbox'],r['bbox'])>.3: tp=best['player_id']; break
        if tp is None:   # bridged over a gap <= 1.5 s
            for pid in ('P1','P2','P3','P4'):
                bx=[(f,p['bbox']) for f in range(r['frame']-int(1.5*fps),r['frame']+int(1.5*fps)+1) for p in PB.get(f,[]) if p['player_id']==pid]
                a=max([x for x in bx if x[0]<=r['frame']],default=None,key=lambda x:x[0]); b=min([x for x in bx if x[0]>=r['frame']],default=None,key=lambda x:x[0])
                if a and b and b[0]-a[0]<=1.5*fps:
                    s=(r['frame']-a[0])/max(b[0]-a[0],1); box=[a[1][i]+s*(b[1][i]-a[1][i]) for i in range(4)]
                    if iou(box,r['bbox'])>.3: tp=pid; break
        if tp: c['tracked']+=1
        m=min(preds,key=lambda p:abs(p['t']-r['t']),default=None)
        if m is None or abs(m['t']-r['t'])>.2: continue
        c['matched']+=1
        if tp and m['hitter']==tp: c['ok']+=1
        else:
            c['wrong' if tp else 'untracked_matched']+=1; errs.append((r['t'],tp,m['hitter']))
    return c,errs
def work(args):
    k,name=args
    tdir=Path(base.PL)/'art'/name/k; tdir.mkdir(parents=True,exist_ok=True); src=Path(base.art(k))
    for f in os.listdir(src):
        if f.startswith(('probe','calibration','shuttle')) and not (tdir/f).exists(): os.symlink(src/f,tdir/f)
    shutil.copy(f'{base.PL}/tracks/{name}/{k}.json',tdir/'players.json')
    if not (tdir/'shuttle.json').exists():   # new videos: no production shuttle run; stub (Ctx/AmClip read it, both replace it)
        json.dump({'video_id':base.meta(k).video_id,'points':[]},open(tdir/'shuttle.json','w'))
    cp=Path(f'{base.PL}/cands/{k}.json'); cp=cp if cp.exists() else Path(f'{INP}/cands/{k}.json')
    c=base.rt.Ctx(k,str(tdir),str(cp))
    try:
        from rallyiq.perception.players.postprocess import without_bridged
        from rallyiq.perception.shuttle import stage as S
        pl=without_bridged(c.pl)
        if pl is not c.pl:   # same as shuttle stage.run: bridged boxes are not observations
            c.region,c.support,c.mode=S.court_lock(c.cal,pl); c.rest=S.rest_area(c.cal,pl); c.strict,c.held=S.contact_tests(pl,c.meta,'box')
            c.own=S.CourtOwnership(pl,c.meta.fps,c.meta.width) or None
    except ImportError: pass
    c.cands={f:[x for x in v if x[2]>=.3] for f,v in c.cands.items()}
    tr,_=c.run(peak=.3)
    open(tdir/'shuttle_rt.json','w').write(tr.model_dump_json())
    truth=AH.load_truth(INP,LAB[k])[k] if k in LAB else {'set':'held2','windows':[],'labels':[]}; clip=AH.AmClip(k,tdir,truth); clip.shuttle=shuttle_from_contract(tr)
    lp=LOVO/f'lovo_{k}.json'
    ev=replace(EventsConfig(),**{**AH.AMATEUR_BASE,'hit_scorer':str(lp if lp.exists() else LOVO/'full.json')})
    preds=clip.predict_full(ev); s=AH.score_clip(clip,preds) if k in LAB else {'tp':0,'fp':0,'fn':0}
    T=json.load(open(tdir/'players.json')); att,errs=attribution(k,T,preds,clip.fps)
    return k,{'hits':{x:s[x] for x in ('tp','fp','fn')},'attr':att,'errs':errs,'preds':preds}
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--keys'); a=ap.parse_args()
    keys=a.keys.split(',') if a.keys else base.DEV+base.HELD
    hp=f'{base.PL}/ckpt/hits_{a.name}.json'; out=json.load(open(hp)) if os.path.exists(hp) else {}
    with Pool(int(os.environ.get('NP',3))) as p:
        for k,r in p.imap_unordered(work,[(k,a.name) for k in keys]): out[k]=r; print(k,r['hits'],r['attr'],flush=True)
    json.dump(out,open(f'{base.PL}/ckpt/hits_{a.name}.json','w'))
    for grp,ks in (('dev',[k for k in keys if k in base.DEV]),('held',[k for k in keys if k in base.HELD])):
        if not ks: continue
        t={x:sum(out[k]['hits'][x] for k in ks) for x in ('tp','fp','fn')}; A={x:sum(out[k]['attr'][x] for k in ks) for x in out[ks[0]]['attr']}
        print(f"{a.name} {grp}: hitF1 {2*t['tp']/max(2*t['tp']+t['fp']+t['fn'],1):.4f} {t}  attr {A['ok']}/{A['matched']} ({A['ok']/max(A['matched'],1):.3f}) tracked {A['tracked']}/{A['n']}")
