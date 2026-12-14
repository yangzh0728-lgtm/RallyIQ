"""det.py WEIGHTS NAME KEY SRC ARTDIR [RANGES]: production-identical shuttle detection (one background median per
calibration segment, same windowing/averaging as detector.py) -> ckpt/cands_NAME/KEY.json, peaks >= THR (env, 0.05), top TOPK
(env, 5). RANGES 'a-b,c-d' in seconds; omitted = whole video. Resumable: skips if output exists."""
import sys,os,json,time,gzip
from pathlib import Path
import numpy as np, cv2, torch
REPO=os.environ.get('REPO','/Volumes/T7/RallyIQ_training/shuttle_v12/repo'); sys.path.insert(0,REPO)
from rallyiq.perception.shuttle.detector import HeatmapShuttleDetector,DetectorConfig
from rallyiq.perception.shuttle.heatmap import extract_peaks
from rallyiq.perception.shuttle.model import INPUT_WIDTH,INPUT_HEIGHT
from rallyiq.perception.shuttle.stage import segments_for
from rallyiq.contracts import CourtCalibration,VideoMeta
B=Path('/Volumes/T7/RallyIQ_training/shuttle_v12')
Wt,name,k,src,ad=sys.argv[1:6]; rng=sys.argv[6] if len(sys.argv)>6 else ''
THR=float(os.environ.get('THR','0.05')); TOPK=int(os.environ.get('TOPK','5'))
out=B/f'ckpt/cands_{name}/{k}.json'; out.parent.mkdir(parents=True,exist_ok=True)
if out.exists(): print('skip',k); sys.exit()
def rd(d,n):
    for p in (f'{d}/{n}.json',f'{d}/{n}.json.gz'):
        if os.path.exists(p): return gzip.open(p,'rt').read() if p.endswith('gz') else open(p).read()
det=HeatmapShuttleDetector(Path(Wt).expanduser(),DetectorConfig(peak_threshold=THR,top_k=TOPK))
meta=VideoMeta.model_validate_json(rd(ad,'probe')); cj=rd(ad,'calibration')
fps=meta.fps; stride=max(1,round(fps/30)); Lq=det.seq_len
segs=segments_for(meta,CourtCalibration.model_validate_json(cj) if cj else None,'off')
mp=B/f'ckpt/med/{k}.npy'; mp.parent.mkdir(exist_ok=True)
if mp.exists(): mm=np.load(mp)
else: mm=np.stack([m.cpu().numpy() if hasattr(m,'cpu') else m for m in det._medians(Path(src),segs)]); np.save(mp,mm)
meds=[torch.from_numpy(m).to(det.device) for m in mm]
def bgf(f): return meds[next((i for i,s in enumerate(segs) if s.start<=f<=s.end),len(segs)-1)]
cap=cv2.VideoCapture(src); N=int(cap.get(7))
ranges=[[max(0,int(float(a)*fps)),min(N-1,int(float(b)*fps))] for a,b in (r.split('-') for r in rng.split(','))] if rng else []
if not ranges: ranges=[[s,min(s+2999,N-1)] for s in range(0,N,3000)]
res={}; t0=time.time(); H0=W0=None
for s,e in ranges:
    cap.set(1,s); frames=[]
    for f in range(s,e+1):
        ok,im=cap.read()
        if not ok: break
        H0,W0=im.shape[:2]; frames.append(det._prep_u8(im,None))
    acc={}; accw={}
    for o in range(stride):
        idx=list(range(o,len(frames),stride))
        if not idx: continue
        starts=list(range(0,max(1,len(idx)-Lq+1)))+[len(idx)-Lq+j for j in range(1,Lq) if len(idx)-Lq+j>0]
        wins=[]
        for st in starts:
            w=idx[st:st+Lq]; n_real=len(w); w=w+[w[-1]]*(Lq-len(w)); wins.append((w,n_real))
        for b0 in range(0,len(wins),8):
            bt=wins[b0:b0+8]
            x=torch.from_numpy(np.stack([np.concatenate([frames[i] for i in w],0) for w,_ in bt])).to(det.device).float().div_(255.)
            x=torch.cat([torch.stack([bgf(s+w[0]) for w,_ in bt]),x],1)
            with torch.no_grad(): y=det.net(x).float().cpu().numpy()
            for (w,n_real),hms in zip(bt,y):
                for pos,i in enumerate(w[:n_real]):
                    wt=float(det.weights_vec[pos]); acc[i]=acc.get(i,0)+wt*hms[pos]; accw[i]=accw.get(i,0)+wt
    sx,sy=W0/INPUT_WIDTH,H0/INPUT_HEIGHT
    for i in acc:
        pk=extract_peaks(acc[i]/max(accw[i],1e-6),THR,TOPK)
        if pk: res[str(s+i)]={'candidates':[[round((x+.5)*sx-.5,2),round((y+.5)*sy-.5,2),round(float(sc),4)] for x,y,sc in pk],'selected':-1}
    print(k,s,e,round(time.time()-t0),'s',flush=True)
tmp=str(out)+'.tmp'
json.dump({'detector':name,'frame_size':[W0,H0],'thr':THR,'ranges':ranges,'frames':res},open(tmp,'w')); os.replace(tmp,out)
print('done',k,len(res),round(time.time()-t0))
