"""3D flight features for every hand-labelled tracklet of train_v5 (feats.pkl) -> ckpt/f3d_feats.pkl
{idx: [per-flight dicts]} (flights = tracklet split at its hard turns, >= 8 points)."""
import os,sys,json,pickle,gzip
sys.path.insert(0,'/Volumes/T7/RallyIQ_training/shuttle_v12/repo')
import numpy as np, warnings; warnings.filterwarnings('ignore')
from rallyiq.perception.shuttle.flight3d import FlightGeometry
from multiprocessing import Pool
B5='/Users/mac/Desktop/RallyIQ/train_v5'
al=pickle.load(open(B5+'/inputs/feats.pkl','rb'))
def rd(d,n):
    for p in (f'{d}/{n}.json',f'{d}/{n}.json.gz'):
        if os.path.exists(p): return json.loads(gzip.open(p,'rt').read() if p.endswith('gz') else open(p).read())
G={}
def geo(k,f):
    if k not in G:
        d=f'{B5}/inputs_C/new_runs/{k}'; cal=rd(d,'calibration'); pr=rd(d,'probe')
        G[k]=[(s['start_frame'],s['end_frame'],FlightGeometry(s['homography'],pr['width'],pr['height'],pr['fps'])) for s in cal['segments']]
    return next((g for a,b,g in G[k] if a<=f<=b),G[k][-1][2])
def one(i):
    t=al[i]; xy=t['xy']; fr=[f for f,_ in xy]; pts=[q for _,q in xy]
    cuts=[f for f,_ in t['turns']]
    out=[]; start=0
    bounds=[0]+[fr.index(c)+1 for c in cuts if c in fr]+[len(fr)]
    for a,b in zip(bounds,bounds[1:]):
        if b-a<8: continue
        # long flights: cap at 90 points (the fit is per flight anyway)
        a2,b2=a,min(b,a+90)
        r=geo(t['key'],fr[a2]).flight(fr[a2:b2],pts[a2:b2])
        if r: out.append(r)
    return i,out
if __name__=='__main__':
    res={}
    with Pool(4) as p:
        for n,(i,o) in enumerate(p.imap_unordered(one,range(len(al)),chunksize=4)):
            res[i]=o
            if n%100==0: print(n,flush=True)
    pickle.dump(res,open('ckpt/f3d_feats.pkl','wb')); print('done',len(res))
