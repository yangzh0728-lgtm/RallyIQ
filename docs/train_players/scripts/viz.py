"""viz.py NAME KEY FRAME [FRAME...]: draw track boxes (ids) + raw dets (thin red) -> PL/sheets/viz/"""
import sys,os,json,cv2,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
name,k=sys.argv[1:3]; frames=[int(x) for x in sys.argv[3:]]
T={f['frame']:f['players'] for f in json.load(open(f'{base.PL}/tracks/{name}/{k}.json'))['frames']}
dp=f'{base.PL}/dumps/{k}.npz'; d=np.load(dp if os.path.exists(dp) else f'{base.rt.B}/dumps/{k}.npz')
cap=cv2.VideoCapture(base.src(k)); os.makedirs(f'{base.PL}/sheets/viz',exist_ok=True)
C={'P1':(255,80,80),'P2':(80,80,255),'P3':(255,200,0),'P4':(0,200,255)}
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,img=cap.read()
    for i in np.where(d['frame']==f)[0]:
        x1,y1,x2,y2=d['bbox'][i].astype(int); cv2.rectangle(img,(x1,y1),(x2,y2),(0,0,255),1); cv2.putText(img,'%.2f'%d['score'][i],(x1,y2+18),0,.6,(0,0,255),2)
    for p in T.get(f,[]):
        x1,y1,x2,y2=np.array(p['bbox']).astype(int); c=C.get(p['player_id'],(255,255,255))
        cv2.rectangle(img,(x1,y1),(x2,y2),c,3 if not p.get('interpolated') else 1); cv2.putText(img,p['player_id']+('i' if p.get('interpolated') else ''),(x1,y1-8),0,1,c,3)
    cv2.putText(img,f'{k} f{f} {name}',(20,40),0,1.2,(255,255,255),3)
    cv2.imwrite(f'{base.PL}/sheets/viz/{name}_{k}_{f}.jpg',cv2.resize(img,(1600,900)))
