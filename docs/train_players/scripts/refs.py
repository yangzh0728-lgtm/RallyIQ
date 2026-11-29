"""refs.py KEY: reference sheet: crops of the 4 tracked players (base tracks) at 3 clean times -> sheets/ref/KEY.jpg"""
import sys,os,json,cv2,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
from covmetric import iou
k=sys.argv[1]; T=json.load(open(f'{base.PL}/tracks/base/{k}.json'))['frames']; n=len(T)
ts=base.hit_times(k); fps=base.meta(k).fps
def clean(f):
    ps=[p for p in f['players'] if not p.get('interpolated')]
    if len(ps)!=4: return False
    return all(iou(a['bbox'],b['bbox'])==0 for i,a in enumerate(ps) for b in ps[i+1:])
picks=[]
for q in (.2,.5,.8):
    t0=ts[int(q*(len(ts)-1))]; best=None
    for f in T:
        if abs(f['frame']/fps-t0)<6 and clean(f): 
            if best is None or abs(f['frame']/fps-t0)<abs(best['frame']/fps-t0): best=f
    if best: picks.append(best)
cap=cv2.VideoCapture(base.src(k)); rows=[]
for f in picks:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f['frame']); ok,img=cap.read(); crops=[]
    for p in sorted(f['players'],key=lambda p:p['player_id']):
        x1,y1,x2,y2=[int(v) for v in p['bbox']]; h=y2-y1; pad=int(.1*h)
        c=img[max(y1-pad,0):y2+pad,max(x1-pad,0):x2+pad]; c=cv2.resize(c,(int(300*c.shape[1]/c.shape[0]),300))
        c=cv2.copyMakeBorder(c,40,5,5,5,cv2.BORDER_CONSTANT,value=(255,255,255)); cv2.putText(c,p['player_id']+' '+p['side'],(5,30),0,.9,(0,0,0),2); crops.append(c)
    W=sum(c.shape[1] for c in crops); row=np.hstack(crops); cv2.putText(row,'',(0,0),0,1,0)
    lab=np.full((40,W,3),255,np.uint8); cv2.putText(lab,f'frame {f["frame"]} t={f["frame"]/fps:.1f}s',(5,30),0,.9,(0,0,0),2)
    rows.append(np.vstack([lab,row]))
W=max(r.shape[1] for r in rows); rows=[cv2.copyMakeBorder(r,0,0,0,W-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for r in rows]
os.makedirs(f'{base.PL}/sheets/ref',exist_ok=True); cv2.imwrite(f'{base.PL}/sheets/ref/{k}.jpg',np.vstack(rows)); print(k,[f['frame'] for f in picks])
