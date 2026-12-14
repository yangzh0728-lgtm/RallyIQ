"""test_eval.py LABELS.json CANDDIR [CANDDIR...] [--f3d] [--thr 0.3] [--w3d JSON]: frame-level shuttle metrics on the
Claude-labelled held-out frames (shuttle_v12/LABEL_PROTOCOL.md). Tracks are rebuilt from window candidates (>= thr) with the
repo tracker; a track point counts as ours when within TOLpx (20) of the truth."""
import os,sys,json,math,argparse,warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('RTREPO','/Volumes/T7/RallyIQ_training/shuttle_v12/repo')
sys.path.insert(0,'/Users/mac/Desktop/RallyIQ/train_v5/scripts')
import rt
from rallyiq.perception.shuttle import stage as S, ownership as OW
from rallyiq.perception.shuttle.flight3d import geometry_for
from multiprocessing import Pool
B='/Volumes/T7/RallyIQ_training/shuttle_v12'
ap=argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('cands',nargs='+'); ap.add_argument('--f3d',action='store_true')
ap.add_argument('--thr',type=float,default=0.3); ap.add_argument('--w3d'); ap.add_argument('--tol',type=float,default=20); ap.add_argument('--tracker',default='{}')
a=ap.parse_args()
L=json.load(open(a.labels))
D='/Users/mac/Desktop/RallyIQ/train_v6/inputs/d'; V='/Users/mac/Desktop/RallyIQ/train_v11/inputs/new_runs'
def art(k): return f'{D}/{k}' if os.path.isdir(f'{D}/{k}') else f'{V}/{k}'
def truth(k):
    items=json.load(open(f'{B}/review/test/{k}/items.json')); out={}
    for f,l in L[k].items():
        t=l['ours'].split(); c=t[0].upper() if t else '?'
        cand=lambda i: items[str(f)][i-1] if 0<i<=len(items[str(f)]) else None
        pos=None
        if c=='F' and len(t)>1: pos=cand(int(t[1]))
        elif c=='M' and len(t)>2: pos=(float(t[1]),float(t[2]))
        rest=cand(int(t[1])) if c=='R' and len(t)>1 else None
        fo=[cand(i) for i in l.get('foreign',[]) if cand(i)]
        out[int(f)]=dict(c=c,pos=pos,rest=rest,fo=fo,conf=l.get('conf'))
    return out
def work(arg):
    k,cd=arg
    if a.w3d: w=json.loads(a.w3d); OW.WEIGHTS_3D.update(w[0]); OW.WEIGHTS_3D_ONLY.update(w[1])
    c=rt.Ctx(k,art(k),f'{cd}/{k}.json'); c.cands={f:[x for x in v if x[2]>=a.thr] for f,v in c.cands.items()}
    geo=geometry_for(c.cal,c.meta.width,c.meta.height,c.meta.fps) if a.f3d else None
    o=S.CourtOwnership(c.pl,c.meta.fps,c.meta.width,geo); c.own=o if o else None
    tr,_=c.run(peak=a.thr,**json.loads(a.tracker)); P={p.frame:(p.x,p.y) for p in tr.points}
    T=truth(k); r=dict(tp=0,fn=0,wrong=0,fp=0,fp_foreign=0,fp_rest=0,n_fl=0,n_none=0)
    for f,t in T.items():
        p=P.get(f)
        if t['c'] in ('F','M') and t['pos']:
            r['n_fl']+=1
            if p is None: r['fn']+=1
            elif math.dist(p,t['pos'])<=a.tol: r['tp']+=1
            else: r['wrong']+=1
        elif t['c'] in ('0','R'):
            r['n_none']+=1
            if p is not None:
                if any(math.dist(p,q)<=a.tol for q in t['fo']): r['fp_foreign']+=1
                elif t['rest'] and math.dist(p,t['rest'])<=a.tol: r['fp_rest']+=1
                else: r['fp']+=1
    return k,cd,r
if __name__=='__main__':
    jobs=[(k,cd) for cd in a.cands for k in sorted(L)]
    with Pool(int(os.environ.get('NP','4'))) as p: res=p.map(work,jobs)
    for cd in a.cands:
        T={}
        for k,c2,r in res:
            if c2!=cd: continue
            print(' ',os.path.basename(cd),k,r)
            for q,v in r.items(): T[q]=T.get(q,0)+v
        P=T['tp']/max(T['tp']+T['wrong']+T['fp']+T['fp_foreign'],1); R=T['tp']/max(T['n_fl'],1)
        print(os.path.basename(cd),'P %.3f R %.3f F1 %.3f'%(P,R,2*P*R/max(P+R,1e-9)),T)
