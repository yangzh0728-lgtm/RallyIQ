"""trk_eval.py CANDDIR [key=val tracker overrides]: v5 track metrics (hit-to-hit flights ok/wrong/miss; hand-labelled
foreign / ours tracklet frames kept) for tracks rebuilt from CANDDIR/<key>.json with the repo in RTREPO."""
import os,sys
os.environ.setdefault('RTREPO','/Volumes/T7/RallyIQ_training/shuttle_v12/repo')
sys.path.insert(0,'/Users/mac/Desktop/RallyIQ/train_v5/scripts')
import rt,metric,pickle,json
from rallyiq.perception.shuttle import stage as S
from rallyiq.perception.shuttle.flight3d import geometry_for
F3D=os.environ.get('F3D','0')=='1'
from rallyiq.perception.shuttle import ownership as OW
if os.environ.get('W3D'):
    _w=json.loads(os.environ['W3D']); OW.WEIGHTS_3D.update(_w[0]); OW.WEIGHTS_3D_ONLY.update(_w[1])
from lab import F,O
from multiprocessing import Pool
al=pickle.load(open(rt.B+'/inputs/feats.pkl','rb'))
CD=sys.argv[1]; TOL=float(os.environ.get("TOL","6"))
def f(a):
    k,ov=a; c=rt.Ctx(k,f'{rt.B}/inputs_C/new_runs/{k}',f'{CD}/{k}.json')
    if os.environ.get('W3D_DIR'):
        _w=json.load(open(os.environ['W3D_DIR']+f'/{k}.json')); OW.WEIGHTS_3D.update(_w[0]); OW.WEIGHTS_3D_ONLY.update(_w[1])
    if F3D:
        o=S.CourtOwnership(c.pl,c.meta.fps,c.meta.width,geometry_for(c.cal,c.meta.width,c.meta.height,c.meta.fps)); c.own=o if o else None
    tr,_=c.run(**ov); pts={p.frame:(p.x,p.y) for p in tr.points}
    s,w=metric.score(k,pts)
    def kept(S):
        n=h=0
        for i in S:
            t=al[i]
            if t['key']!=k: continue
            for g,q in t['xy']:
                n+=1; r=pts.get(g); h+=(r is not None and abs(r[0]-q[0])+abs(r[1]-q[1])<TOL)
        return h,n
    return k,s,w,kept(F),kept(O),len(tr.points)
if __name__=='__main__':
    ov=dict(a.split('=') for a in sys.argv[2:]); ov={k:(v!='0' if k=='own' else float(v)) for k,v in ov.items()}
    T={'ok':0,'wrong':0,'miss':0,'n':0,'badfl':0,'fl':0};K=[[0,0],[0,0]]
    with Pool(int(os.environ.get('NP','3'))) as p:
        for k,s,w,*kk,n in p.imap(f,[(k,ov) for k in sorted(rt.IDS)]):
            print(k,s,kk,n,flush=True)
            for q in T:T[q]+=s[q]
            for a,b in zip(K,kk): a[0]+=b[0];a[1]+=b[1]
    print('TOTAL',T,'foreign kept',K[0],'ours kept',K[1])
