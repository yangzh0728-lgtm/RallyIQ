"""hitsheet.py NAME KEY: one sheet per predicted hit (ckpt/hits_NAME.json) -> sheets/hit/<KEY>_t<ms>.jpg + labels/hit_items_<KEY>.json.
2x2 panels at -10,-4,0,+6 frames (approx -0.17..+0.1 s at 60 fps); boxes = pose detections at the hit frame (numbered, same in all
panels); red circle = re-tracked shuttle. Labellers pick the box number of the player who hits."""
import sys,os,json,numpy as np,cv2; sys.path.insert(0,os.path.dirname(__file__)); import base
name,k=sys.argv[1:3]
H=json.load(open(f'{base.PL}/ckpt/hits_{name}.json'))[k]; fps=base.meta(k).fps
S={p['frame']:(p['x'],p['y']) for p in json.load(open(f'{base.PL}/art/{name}/{k}/shuttle_rt.json'))['points'] if p.get('x') is not None}
d=np.load(base.dump_path(k)); fr=d['frame']; bb=d['bbox']; sc=d['score']
cap=cv2.VideoCapture(base.src(k)); out=f'{base.PL}/sheets/hit'; os.makedirs(out,exist_ok=True); items=[]
def grab(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,img=cap.read(); return img if ok else None
for h in H['preds']:
    f0=int(round(h['t']*fps))//2*2; idx=np.where(fr==f0)[0]
    dets=[{'n':j,'bbox':[round(float(v),1) for v in bb[i]],'score':round(float(sc[i]),3)} for j,i in enumerate(idx)]
    panels=[]
    for off in (-10,-4,0,6):
        img=grab(max(f0+off,0))
        if img is None: img=np.zeros((1080,1920,3),np.uint8)
        for dt in dets:
            x1,y1,x2,y2=map(int,dt['bbox']); col=(0,255,0) if dt['score']>=.4 else (0,160,255)
            cv2.rectangle(img,(x1,y1),(x2,y2),col,3 if off==0 else 1)
            cv2.putText(img,str(dt['n']),(x1,max(y1-8,30)),cv2.FONT_HERSHEY_SIMPLEX,1.6,(0,0,0),7); cv2.putText(img,str(dt['n']),(x1,max(y1-8,30)),cv2.FONT_HERSHEY_SIMPLEX,1.6,(255,255,255),3)
        sp=next((S[f] for f in (f0+off,f0+off-1,f0+off+1) if f in S),None)
        if sp: cv2.circle(img,(int(sp[0]),int(sp[1])),22,(0,0,255),4)
        cv2.putText(img,f'{off:+d} fr',(30,70),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,255),5)
        panels.append(cv2.resize(img,(960,540)))
    sheet=np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])])
    nm=f'{k}_t{int(h["t"]*1000):07d}.jpg'; cv2.imwrite(f'{out}/{nm}',sheet,[cv2.IMWRITE_JPEG_QUALITY,88])
    items.append({'key':k,'t':h['t'],'frame':f0,'sheet':nm,'dets':dets,'pred_hitter':h['hitter']})
json.dump(items,open(f'{base.PL}/labels/hit_items_{k}.json','w'))
print(k,len(items),'sheets')
