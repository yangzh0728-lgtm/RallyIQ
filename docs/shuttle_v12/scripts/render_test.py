"""render_test.py KEY ARTDIR SRC STEP CANDDIR...: one review image per sampled frame (every STEP frames inside the
ranges of the first cand file): full frame with court + our players + numbered candidates (union of the cand dirs,
>=0.05, merged within 10 px, top 8), and per candidate a crop at t-3*s and t (s = fps/30 stride).
-> review/test/KEY/<frame>.jpg + items.json {frame: [[x,y],...]}"""
import sys,os,json,gzip,math
import cv2,numpy as np
B='/Volumes/T7/RallyIQ_training/shuttle_v12'
k,ad,src,step=sys.argv[1:5]; step=int(step); cds=sys.argv[5:]
def rd(n):
    for p in (f'{ad}/{n}.json',f'{ad}/{n}.json.gz'):
        if os.path.exists(p): return json.loads(gzip.open(p,'rt').read() if p.endswith('gz') else open(p).read())
cal=rd('calibration'); pl=rd('players'); probe=rd('probe'); fps=probe['fps']; s=max(1,round(fps/30))
PF={f['frame']:f['players'] for f in pl['frames']}
C=[json.load(open(f'{d}/{k}.json')) for d in cds]
ranges=C[0]['ranges']
out=os.environ.get('OUT',f'{B}/review/test')+f'/{k}'; os.makedirs(out,exist_ok=True)
cap=cv2.VideoCapture(src)
BUF={}; POS=[-1]
def grab(f):
    if f in BUF: return BUF[f]
    if f<POS[0] or f>POS[0]+600:
        cap.set(1,f); POS[0]=f-1
    while POS[0]<f:
        ok,im=cap.read(); POS[0]+=1
        if not ok: return None
        BUF[POS[0]]=im
        for q in [q for q in BUF if q<POS[0]-80]: del BUF[q]
    return BUF.get(f)
def cands(f):
    al=[]
    for c in C:
        for x,y,sc in c['frames'].get(str(f),{'candidates':[]})['candidates']: al.append((sc,x,y))
    al.sort(reverse=True); m=[]
    for sc,x,y in al:
        if all(math.hypot(x-a,y-b)>10 for a,b in m): m.append((x,y))
    return m[:8]
def seg(f):
    for g in cal['segments']:
        if g['start_frame']<=f<=g['end_frame']: return g
    return cal['segments'][-1]
items={}
LIM=int(os.environ.get('LIMIT','0'))
for a,b in ranges[:1] if LIM else ranges:
    for f in range(a+ (step-a%step)%step, b+1, step):
        if LIM and len(items)>=LIM: break
        im=grab(f); pv=grab(max(0,f-3*s))
        if im is None: continue
        H,Wd=im.shape[:2]; m=cands(f); items[f]=m
        big=im.copy()
        ic=np.array(seg(f)['image_corners'],np.int32); cv2.polylines(big,[ic],True,(0,220,255),2)
        for p in PF.get(f,[]):
            if p['player_id'] in('P1','P2','P3','P4'):
                x1,y1,x2,y2=map(int,p['bbox']); cv2.rectangle(big,(x1,y1),(x2,y2),(0,200,0),2); cv2.putText(big,p['player_id'],(x1,y1-6),0,1,(0,200,0),2)
        for gx in range(0,Wd,200): cv2.putText(big,str(gx),(gx+2,H-8),0,.8,(255,255,255),2); cv2.line(big,(gx,H-30),(gx,H),(255,255,255),2)
        for gy in range(0,H,200): cv2.putText(big,str(gy),(4,gy+24),0,.8,(255,255,255),2); cv2.line(big,(0,gy),(30,gy),(255,255,255),2)
        for i,(x,y) in enumerate(m):
            cv2.circle(big,(int(x),int(y)),16,(0,0,255),2); cv2.putText(big,str(i+1),(int(x)+16,int(y)-14),0,1.1,(0,0,255),3)
        top=cv2.resize(big,(1280,720),interpolation=cv2.INTER_AREA)
        cw=125; rows=[]
        seq=[grab(f+d*s) for d in range(-12,13,3)]; seq=[q for q in seq if q is not None]
        blend=np.max(np.stack(seq),0) if seq else im
        for i,(x,y) in enumerate(m):
            pr=[]
            for src_im,half in ((pv,50),(im,50),(blend,120)):
                x0,y0=int(x)-half,int(y)-half; pad=cv2.copyMakeBorder(src_im,130,130,130,130,cv2.BORDER_CONSTANT)
                cr=pad[y0+130:y0+130+2*half,x0+130:x0+130+2*half]; cr=cv2.resize(cr,(cw,cw),interpolation=cv2.INTER_CUBIC)
                cv2.circle(cr,(cw//2,cw//2),int(22*50/half*cw/150),(0,0,255),1); pr.append(cr)
            cell=np.hstack(pr); lab=np.zeros((24,cell.shape[1],3),np.uint8); cv2.putText(lab,f'#{i+1}  t-3 | t | path +-0.2s (wider)',(4,17),0,.5,(255,255,255),1)
            rows.append(np.vstack([lab,cell]))
        while len(rows)<9: rows.append(np.zeros((24+cw,3*cw,3),np.uint8))
        rows=rows[:9]
        grid=np.vstack([np.hstack(rows[r*3:r*3+3]) for r in range(3)])
        grid=cv2.copyMakeBorder(grid,0,0,0,max(0,1280-grid.shape[1]),cv2.BORDER_CONSTANT)[:, :1280]
        hdr=np.zeros((34,1280,3),np.uint8); cv2.putText(hdr,f'{k}  frame {f}  t={f/fps:.2f}s',(8,24),0,.8,(255,255,255),2)
        cv2.imwrite(f'{out}/{f:06d}.jpg',np.vstack([hdr,top,grid]),[cv2.IMWRITE_JPEG_QUALITY,88])
json.dump(items,open(f'{out}/items.json','w'))
print(k,len(items))
