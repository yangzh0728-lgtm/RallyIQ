"""Fit 3D ownership terms on the tracker's own ownership calls (ckpt/calls_v5.pkl), LOVO by video."""
import sys,pickle,math,json,numpy as np
from sklearn.metrics import roc_auc_score
C=pickle.load(open('ckpt/calls_v5.pkl','rb'))
rows=[]
for c in C:
    n=len(c['frames']); 
    if c['nF']>=0.5*n: y=1
    elif c['nOurs']>=0.5*n and c['nF']==0: y=0
    else: continue
    rows.append((c,y,n))
print('labelled calls',len(rows),'foreign',sum(r[1] for r in rows),'with players',sum(r[0]['zo'] is not None for r in rows))
def agg(fl,minp):
    fl=[f for f in fl if f['n']>=minp]
    if not fl: return None
    w=np.array([f['n'] for f in fl],float); W=w.sum(); w/=W; g=lambda k: float((w*np.array([f[k] for f in fl])).sum())
    return [g('off_x'), math.log((g('rms_box')+2)/(g('rms')+2)), g('inside'), 1.0], W
def lr_offset(X,y,w,off,l2=1.0,it=60):
    b=np.zeros(X.shape[1])
    for _ in range(it):
        z=off+X@b; p=1/(1+np.exp(-np.clip(z,-30,30))); g=X.T@(w*(p-y))+l2*np.r_[b[:-1],0]; H=(X*(w*p*(1-p))[:,None]).T@X+l2*np.diag(np.r_[np.ones(len(b)-1),0])+1e-6*np.eye(len(b))
        b-=np.linalg.solve(H,g)
    return b
y=np.array([r[1] for r in rows]); n=np.array([r[2] for r in rows]); G=np.array([r[0]['key'] for r in rows])
hasow=np.array([r[0]['zo'] is not None for r in rows])
zo=np.array([r[0]['zo'] if r[0]['zo'] is not None else r[0]['prior'] for r in rows])
def rep(nm,z):
    p=1/(1+np.exp(-np.clip(z,-30,30))); s=[nm,'AUC %.4f'%roc_auc_score(y,p)]
    for th in (.5,.9): s.append('th%.1f Fpts %.3f Opts %.4f'%(th,n[(y==1)&(p>th)].sum()/n[y==1].sum(),n[(y==0)&(p>th)].sum()/n[y==0].sum()))
    print(*s)
rep('old',np.where(hasow,zo,-50))
best=None
for minp in (8,12,16,24):
    A=[agg(r[0]['fl'],minp) for r in rows]; has3=np.array([a is not None for a in A]); X=np.array([a[0] if a else [0,0,0,0] for a in A])
    for cols in ([0,1,2,3],[1,2,3]):
        for wmode in ('1','n'):
            w=np.ones(len(y)) if wmode=='1' else np.minimum(n,100)/20.
            Xc=X[:,cols]; zn=np.where(hasow,zo,-50.)
            for g in set(G):
                tr=(G!=g)&has3&hasow; te=(G==g)&has3&hasow
                if tr.sum() and te.sum(): zn[te]=zo[te]+Xc[te]@lr_offset(Xc[tr],y[tr],w[tr],zo[tr])
                tr2=(G!=g)&has3; te2=(G==g)&has3&~hasow
                if te2.sum(): zn[te2]=zo[te2]+Xc[te2]@lr_offset(Xc[tr2],y[tr2],w[tr2],zo[tr2])
            rep(f'min{minp} cols{cols} w{wmode}',zn)
# full-data weights
A=[agg(r[0]['fl'],8) for r in rows]; has3=np.array([a is not None for a in A]); X=np.array([a[0] if a else [0,0,0,0] for a in A]); w=np.minimum(n,100)/20.
for cols,nm in (([0,1,2,3],'withoff'),([1,2,3],'nooff')):
    Xc=X[:,cols]; tr=has3&hasow; b=lr_offset(Xc[tr],y[tr],w[tr],zo[tr]); b2=lr_offset(Xc[has3],y[has3],w[has3],zo[has3])
    names=[['off_x','lrat','inside','bias'][i] for i in cols]
    d1={k:0.0 for k in ['off_x','lrat','inside','bias']}; d2=dict(d1); d1.update(dict(zip(names,b.round(3).tolist()))); d2.update(dict(zip(names,b2.round(3).tolist())))
    print('W',nm,json.dumps([d1,d2]))
# LOVO weight sets (config A: with off_x, n-weighted, min 8 points)
import os; os.makedirs('ckpt/w3d_lovo',exist_ok=True)
Xc=X
for g in set(G)|{'own_20260320_0239','own_20260324_0241','own_20260324_0245','own_20260906_0622'}:
    tr=(G!=g)&has3&hasow; b=lr_offset(Xc[tr],y[tr],w[tr],zo[tr]); tr2=(G!=g)&has3; b2=lr_offset(Xc[tr2],y[tr2],w[tr2],zo[tr2])
    nm=['off_x','lrat','inside','bias']
    json.dump([dict(zip(nm,b.round(3).tolist())),dict(zip(nm,b2.round(3).tolist()))],open(f'ckpt/w3d_lovo/{g}.json','w'))
