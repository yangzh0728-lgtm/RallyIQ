"""mos_hp2.py: hard candidates -> review/hp2/mos_NN.jpg: per candidate 3 crops (100 px -> 130 px) at f-2s, f, f+2s
(s = fps/30), red circle r=9 px (orig) at the estimate on the middle crop, id printed. 16 candidates per mosaic (4 x 4)."""
import json,os,cv2,numpy as np
C=json.load(open('ckpt/ft2/hp_cands.json')); V='/Users/mac/Desktop/RallyIQ/train_v11/inputs/new_runs'
os.makedirs('review/hp2',exist_ok=True); tiles={}
for k in sorted({o['k'] for o in C}):
    fps=json.load(open(f'{V}/{k}/probe.json'))['fps']; s=round(fps/30)
    cap=cv2.VideoCapture(f'{V}/{k}/source.mp4'); BUF={}; pos=[-1]
    def grab(f):
        if f in BUF: return BUF[f]
        if f<pos[0] or f>pos[0]+300: cap.set(1,f); pos[0]=f-1
        while pos[0]<f:
            ok,im=cap.read(); pos[0]+=1
            if not ok: return None
            BUF[pos[0]]=im
            for q in [q for q in BUF if q<pos[0]-20]: del BUF[q]
        return BUF.get(f)
    for o in sorted([o for o in C if o['k']==k],key=lambda o:o['frame']):
        x,y=int(o['x']),int(o['y']); r=50; row=[]
        for d in (-2*s,0,2*s):
            im=grab(o['frame']+d)
            if im is None: im=np.zeros((1080,1920,3),np.uint8)
            pad=cv2.copyMakeBorder(im,r,r,r,r,cv2.BORDER_CONSTANT); c=pad[y:y+2*r,x:x+2*r].copy()
            c=cv2.resize(c,(130,130),interpolation=cv2.INTER_CUBIC)
            if d==0: cv2.circle(c,(65,65),12,(0,0,255),1)
            cv2.putText(c,('-2 ' if d<0 else '+2 ' if d>0 else '0 '),(3,125),0,.4,(255,255,255),1); row.append(c)
        t=np.hstack(row); cv2.putText(t,str(o['id']),(3,14),0,.5,(0,255,255),1)
        tiles[o['id']]=cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_CONSTANT,value=(80,80,80))
ids=sorted(tiles)
for m in range(0,len(ids),16):
    g=[tiles[i] for i in ids[m:m+16]]; g+=[np.zeros_like(g[0])]*(16-len(g))
    cv2.imwrite(f'review/hp2/mos_{m//16:02d}.jpg',np.vstack([np.hstack(g[r*4:(r+1)*4]) for r in range(4)]),[cv2.IMWRITE_JPEG_QUALITY,88])
print(len(ids),(len(ids)+15)//16)
