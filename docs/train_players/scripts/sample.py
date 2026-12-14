"""sample.py: pick truth frames per doubles video and render numbered detection sheets.
frames: half near labelled hits (t + U[-0.4,0.4] s), half uniform inside rally windows (hit clusters +-1 s)."""
import sys,json,random,os,cv2,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
def frames_for(k,n=50,seed=12):
    fps=base.meta(k).fps
    ts=base.hit_times(k); rnd=random.Random(f'{seed}-{k}')
    win=[]; 
    for t in ts:
        if win and t-win[-1][1]<3: win[-1][1]=t
        else: win.append([t,t])
    win=[(a-1,b+1) for a,b in win]; tot=sum(b-a for a,b in win)
    out=set()
    tries=0
    while len(out)<n//2 and tries<5000:
        tries+=1; t=rnd.choice(ts)+rnd.uniform(-.4,.4); f=int(round(t*fps))//2*2
        if all(abs(f-g)>fps*0.5 for g in out): out.add(f)
    tries=0
    while len(out)<n and tries<20000:
        tries+=1; x=rnd.uniform(0,tot)
        for a,b in win:
            if x<b-a: t=a+x; break
            x-=b-a
        f=int(round(t*fps))//2*2
        if all(abs(f-g)>fps*0.3 for g in out): out.add(f)
    return sorted(out),fps
def render(k,frames,outdir):
    d=np.load(base.dump_path(k)); fr=d['frame']; bb=d['bbox']; sc=d['score']
    cal=base.calib(k); cap=cv2.VideoCapture(base.src(k)); rows=[]
    os.makedirs(outdir,exist_ok=True)
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,img=cap.read()
        if not ok: print('read fail',k,f); continue
        s=cal.segment_for(f)
        if s and s.homography:
            Hi=np.linalg.inv(np.array(s.homography)); c=np.array([[0,0],[6.1,0],[6.1,13.4],[0,13.4],[0,6.7],[6.1,6.7]],float)
            p=np.c_[c,np.ones(6)]@Hi.T; p=p[:,:2]/p[:,2:]
            cv2.polylines(img,[p[:4].astype(np.int32)],True,(0,255,255),2); cv2.line(img,tuple(p[4].astype(int)),tuple(p[5].astype(int)),(0,255,255),2)
        idx=np.where(fr==f)[0]; dets=[]
        for j,i in enumerate(idx):
            x1,y1,x2,y2=bb[i].astype(int); col=(0,255,0) if sc[i]>=.4 else (0,160,255)
            cv2.rectangle(img,(x1,y1),(x2,y2),col,2)
            cv2.putText(img,str(j),(x1,max(y1-6,20)),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,0,0),5); cv2.putText(img,str(j),(x1,max(y1-6,20)),cv2.FONT_HERSHEY_SIMPLEX,1.1,(255,255,255),2)
            dets.append({'n':j,'bbox':[round(float(v),1) for v in bb[i]],'score':round(float(sc[i]),3)})
        cv2.putText(img,f'{k} f{f}',(20,40),cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,255,255),3)
        name=f"{k}_f{f:06d}.jpg"; os.path.exists(f"{outdir}/{name}") or cv2.imwrite(f'{outdir}/{name}',cv2.resize(img,(1600,900)),[cv2.IMWRITE_JPEG_QUALITY,85])
        rows.append({'key':k,'frame':f,'sheet':name,'dets':dets})
    return rows
if __name__=='__main__':
    allrows=json.load(open(f'{base.PL}/labels/id_items.json')) if os.path.exists(f'{base.PL}/labels/id_items.json') else []
    done={r['key'] for r in allrows}
    for k in [k for k in (sys.argv[1:] or base.DEV) if k not in done]:
        fs,fps=frames_for(k); allrows+=render(k,fs,f'{base.PL}/sheets/id'); print(k,len(fs),flush=True); json.dump(allrows,open(f'{base.PL}/labels/id_items.json','w'),indent=0)
    json.dump(allrows,open(f'{base.PL}/labels/id_items.json','w'),indent=0)
