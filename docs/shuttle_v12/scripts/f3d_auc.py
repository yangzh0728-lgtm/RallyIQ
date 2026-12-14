import sys,pickle,numpy as np
sys.path.insert(0,'/Users/mac/Desktop/RallyIQ/train_v5/scripts')
from lab import F,O
from sklearn.metrics import roc_auc_score
al=pickle.load(open('/Users/mac/Desktop/RallyIQ/train_v5/inputs/feats.pkl','rb'))
R=pickle.load(open('ckpt/f3d_feats.pkl','rb'))
def agg(fl):
    if not fl: return None
    w=np.array([f['n'] for f in fl],float); w/=w.sum()
    g=lambda k: float((w*np.array([f[k] for f in fl])).sum())
    return dict(off_x=g('off_x'),inside=g('inside'),dbox=g('rms_box')-g('rms'),lrat=float(np.log((g('rms_box')+2)/(g('rms')+2))),rms=g('rms'),zmax=g('zmax'),speed=g('speed0'),offmax=max(f['off_x'] for f in fl))
rows=[(i,int(i in F),agg(R[i]),al[i]['key'],al[i]['n']) for i in range(len(al)) if R.get(i)]
print('tracklets with a fit',len(rows),'of',len(al),' foreign',sum(r[1] for r in rows),'of',len(F))
y=np.array([r[1] for r in rows])
for k in rows[0][2]:
    x=np.array([r[2][k] for r in rows]); print(k,'AUC %.3f'%roc_auc_score(y,x), 'median F %.2f ours %.2f'%(np.median(x[y==1]),np.median(x[y==0])))
# per video for the strongest
import collections
