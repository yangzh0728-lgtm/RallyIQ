"""Run the v5 tracker (3D weights zeroed, so tracks = production) on the 17 own videos and record every ownership call:
key, frames, xy, hard turns, z_old, per-flight 3D fits, label from the hand-labelled tracklets (point overlap)."""
import os,sys,pickle,warnings; warnings.filterwarnings('ignore')
os.environ['RTREPO']='/Volumes/T7/RallyIQ_training/shuttle_v12/repo'
sys.path.insert(0,'/Users/mac/Desktop/RallyIQ/train_v5/scripts')
import rt
from lab import F,O
from rallyiq.perception.shuttle import stage as S, ownership as OW
from rallyiq.perception.shuttle.flight3d import geometry_for
from multiprocessing import Pool
OW.WEIGHTS_3D={k:0.0 for k in OW.WEIGHTS_3D}; OW.WEIGHTS_3D_ONLY={k:0.0 for k in OW.WEIGHTS_3D_ONLY}
al=pickle.load(open(rt.B+'/inputs/feats.pkl','rb'))
def one(k):
    c=rt.Ctx(k,f'{rt.B}/inputs_C/new_runs/{k}')
    geo=geometry_for(c.cal,c.meta.width,c.meta.height,c.meta.fps)
    o=S.CourtOwnership(c.pl,c.meta.fps,c.meta.width,geo)
    calls=[]; seen=set(); orig=o.logit
    def lg(frames,xy,turns,conc=0.3):
        z=orig(frames,xy,turns,conc); key=(frames[0],frames[-1],len(frames),tuple(turns))
        if key not in seen:
            seen.add(key); ft=o.features(frames,xy,turns)
            bounds=[0,*[i+1 for i in turns],len(frames)]; fl=[]
            for a,b in zip(bounds,bounds[1:]):
                b=min(b,a+OW.FLIGHT_MAX_POINTS)
                g=geo(int(frames[a])) if (geo and b-a>=8) else None
                r=g.flight(list(frames[a:b]),list(xy[a:b])) if g else None
                if r: fl.append(r)
            zo=None if ft is None else OW.BIAS+OW.CONCURRENCY_WEIGHT*__import__('math').log(conc+0.02)+sum(OW.WEIGHTS[q]*v for q,v in ft.items())
            calls.append(dict(key=k,frames=list(frames),xy=[tuple(p) for p in xy],turns=list(turns),zo=zo,conc=conc,fl=fl,prior=OW.BIAS+OW.CONCURRENCY_WEIGHT*__import__('math').log(conc+0.02)))
        return z
    o.logit=lg; c.own=o
    c.run()
    # label by overlap with hand tracklets
    idx={}
    for i,t in enumerate(al):
        if t['key']!=k: continue
        for g,q in t['xy']: idx.setdefault(g,[]).append((i,q))
    for cl in calls:
        cnt={}
        for f,(x,y) in zip(cl['frames'],cl['xy']):
            for i,q in idx.get(f,[]):
                if abs(q[0]-x)+abs(q[1]-y)<15: cnt[i]=cnt.get(i,0)+1
        nF=sum(v for i,v in cnt.items() if i in F); nO=sum(v for i,v in cnt.items() if i not in F); nH=sum(v for i,v in cnt.items() if i in O)
        cl.update(nF=nF,nOurs=nO,nHand=nH)
    return k,calls
if __name__=='__main__':
    out=[]
    with Pool(4) as p:
        for k,calls in p.imap_unordered(one,sorted(rt.IDS)):
            out+=calls; print(k,len(calls),sum(c['nF']>0 for c in calls),flush=True)
    pickle.dump(out,open('ckpt/calls_v5.pkl','wb')); print('done',len(out))
