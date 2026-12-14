"""Fit the 3D-flight addition to the ownership logit as a logistic regression with the current logit as offset
(LOVO by video), plus a 3D-only model (offset = BIAS) for tracklets without players."""
import sys,pickle,numpy as np
sys.path.insert(0,'/Volumes/T7/RallyIQ_training/shuttle_v12/repo')
from rallyiq.perception.shuttle import ownership as OW
from sklearn.metrics import roc_auc_score
rows=pickle.load(open('ckpt/own_rows.pkl','rb'))
import json,math
CONC=json.load(open('ckpt/concurrency_v5.json'))
PR={k:OW.BIAS+OW.CONCURRENCY_WEIGHT*math.log(c+0.02) for k,c in CONC.items()}
ACT={k:c>=0.05 for k,c in CONC.items()}
F3=['off_x','lrat','inside']
def z_old(r): return PR[r['k']]+sum(OW.WEIGHTS[k]*v for k,v in zip(OW.FEATURES,r['ow'])) if r['ow'] is not None else None
def lr_offset(X,y,w,off,l2=1.0,it=50):
    b=np.zeros(X.shape[1])
    for _ in range(it):
        z=off+X@b; p=1/(1+np.exp(-z)); g=X.T@(w*(p-y))+l2*np.r_[b[:-1],0]; H=(X*(w*p*(1-p))[:,None]).T@X+l2*np.diag(np.r_[np.ones(len(b)-1),0])+1e-9*np.eye(len(b))
        b-=np.linalg.solve(H,g)
    return b
def feats(r): f=r['f3']; return [f[k] for k in F3]+[1.0]
y=np.array([r['y'] for r in rows]); G=np.array([r['k'] for r in rows]); W=np.array([r['w'] for r in rows]); n=np.array([r['n'] for r in rows])
has_ow=np.array([r['ow'] is not None for r in rows]); has3=np.array([r['f3'] is not None for r in rows])
zo=np.array([z_old(r) if r['ow'] is not None else PR[r['k']] for r in rows]); act=np.array([ACT[r['k']] for r in rows])
X=np.array([feats(r) if r['f3'] else [0,0,0,0] for r in rows])
p_old=1/(1+np.exp(-np.where(has_ow&act,zo,-50)))   # production: no players -> no verdict (p=0)
for l2 in (0.3,1.0,3.0):
    zn=zo.copy()
    for g in set(G):
        tr=(G!=g)&has3&has_ow; b=lr_offset(X[tr],y[tr],W[tr],zo[tr],l2)
        te=(G==g)&has3&has_ow; zn[te]=zo[te]+X[te]@b
        tr2=(G!=g)&has3; b2=lr_offset(X[tr2][:,:],y[tr2],W[tr2],zo[tr2],l2)
        te2=(G==g)&has3&~has_ow; zn[te2]=zo[te2]+X[te2]@b2
    zn[~has_ow&~has3]=-50
    zn_all=zn.copy(); zn[~act]=-50
    p_new=1/(1+np.exp(-zn))
    print('l2',l2,'AUC old %.4f new %.4f new-without-conc-gate %.4f'%(roc_auc_score(y,p_old),roc_auc_score(y,p_new),roc_auc_score(y,1/(1+np.exp(-zn_all)))))
    for th in (.5,.7,.9):
        for nm,p in (('old',p_old),('new',p_new)):
            print('  th',th,nm,'foreign frames caught %.3f'%(n[(y==1)&(p>th)].sum()/n[y==1].sum()),'ours frames dropped %.4f'%(n[(y==0)&(p>th)].sum()/n[y==0].sum()),'hand-O dropped',int(((W==1)&(y==0)&(p>th)).sum()))
b=lr_offset(X[has3&has_ow],y[has3&has_ow],W[has3&has_ow],zo[has3&has_ow],1.0); b2=lr_offset(X[has3],y[has3],W[has3],zo[has3],1.0)
print('FULL with players',dict(zip(F3+['bias'],b.round(3))),' 3D only',dict(zip(F3+['bias'],b2.round(3))))
