"""candump.py KEY: production shuttle detector (heatmap.pt, its recommended threshold, per-segment background, roi off)
over the whole video -> /Volumes/T7/RallyIQ_training/players/cands/KEY.json (train_v11 cands format)."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(__file__)); import base
from pathlib import Path
from rallyiq.perception.shuttle.detector import DetectorConfig,HeatmapShuttleDetector,find_weights
from rallyiq.perception.shuttle.stage import segments_for
k=sys.argv[1]; m=base.meta(k); C=base.calib(k)
w=find_weights(os.path.expanduser('~/RallyIQ/weights/shuttle/heatmap.pt')); cfg=DetectorConfig()
det=HeatmapShuttleDetector(w,cfg)
if det.recommended_threshold is not None: cfg.peak_threshold=det.recommended_threshold
t0=time.time(); last=[0]
def prog(p):
    if p-last[0]>=.05: last[0]=p; print(k,f'{p:.2f}',int(time.time()-t0),'s',flush=True)
cands,size=det.detect(Path(base.src(k)),m.fps,m.frame_count,segments_for(m,C,'off'),progress=prog)
os.makedirs(f'{base.PL}/cands',exist_ok=True)
json.dump({'detector':det.name,'frame_size':list(size),'note':'candump.py','frames':{str(f):{'candidates':[[round(float(x),2),round(float(y),2),round(float(s),4)] for x,y,s in v],'selected':-1} for f,v in cands.items() if v}},open(f'{base.PL}/cands/{k}.json','w'))
print(k,'done',len(cands),int(time.time()-t0),'s',flush=True)
