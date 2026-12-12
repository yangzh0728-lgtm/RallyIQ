"""shared helpers for the players thread. Code under test = $RTREPO (default ~/RallyIQ-players)."""
import os,sys,json,gzip
os.environ.setdefault('RTREPO',os.path.expanduser('~/RallyIQ-players'))
sys.path.insert(0,os.path.expanduser('~/Desktop/RallyIQ/train_v5/scripts'))
import rt,replay
import numpy as np
PL='/Volumes/T7/RallyIQ_training/players'
DEV=['own_20260310_01','own_20260320_0239','own_20260324_0241','own_20260906_0622']
HELD=['own_20260302_06']
HELD2=['own_20260302_01','own_20260312_01k']  # coverage/jumps only (no shuttle cands yet)
NEWRUNS=os.path.expanduser('~/Desktop/RallyIQ/train_v11/inputs/new_runs')
V11=json.load(open('/Volumes/T7/RallyIQ_training/train_v11/labels/v11_new.json'))
def art(k):
    p=f'{PL}/newvids/{k}'
    return p if os.path.exists(f'{p}/calibration.json') else f'{NEWRUNS}/{k}'
def meta(k): return rt.VideoMeta.model_validate_json(rt.rd(art(k),'probe'))
def calib(k):
    fp=f'{rt.B}/inputs/fixcal/{k}.json'
    return rt.CourtCalibration.model_validate_json(open(fp).read() if os.path.exists(fp) else rt.rd(art(k),'calibration'))
def dump_path(k):
    p=f'{PL}/dumps/{k}.npz'; return p if os.path.exists(p) else f'{rt.B}/dumps/{k}.npz'
def load_dump(k):
    d=np.load(dump_path(k)); by={}; fr=d['frame'];bb=d['bbox'];kp=d['kps'];sc=d['score'];hi=d['hist'].astype(np.float32)
    from rallyiq.perception.players.models import PersonDetection
    for i in range(len(fr)): by.setdefault(int(fr[i]),[]).append((PersonDetection(bbox=bb[i].copy(),score=float(sc[i]),keypoints=kp[i].copy()),None if np.isnan(hi[i][0]) else hi[i]))
    return by
def run_tracking(k,fmt='auto',**ov):
    """replay production player tracking from the pose dump with the code in $RTREPO (tracker/config overrides via ov)."""
    from rallyiq.perception.players import runner as R
    from rallyiq.perception.players import stage as PS
    from rallyiq.perception.target_court import SegmentRegions
    by=load_dump(k); cal=calib(k); m=meta(k)
    cfg=R.PlayerTrackingConfig(stride=2,match_format=fmt,min_inside_frac=.25); cfg.tracker.fps=m.fps
    for a,b in ov.items(): setattr(cfg.tracker if hasattr(cfg.tracker,a) else cfg,a,b)
    cur={}
    class E:
        def __call__(s,img,far_roi=None):
            rows=by.get(cur['f'],[]); cur['h']={id(d):h for d,h in rows}; return [d for d,_ in rows]
    R.colour_histogram=lambda img,d: cur['h'].get(id(d))
    img=np.zeros((m.height,m.width,3),np.uint8)
    def frames():
        for f in range(0,m.frame_count,2):
            cur['f']=f; yield f,float(m.t_ms(f)),img
    def H(f):
        s=cal.segment_for(f); return np.array(s.homography,float) if s is not None and s.status!='undeterminable' and s.homography else None
    reg=SegmentRegions(cal); cfg.far_boost='off'
    res=R.track_players(frames(),E(),H,cfg,reg.for_frame if reg else None)
    return PS.build_tracks(m.video_id,res,'rtmo-onnx:rtmo-s_body7-640x640.onnx'),res
def hit_times(k):
    """labelled hit times (s): dev from train_v6 hitter_px, others from v11 labels (hits only)."""
    TR=json.load(open(f'{rt.H}/train_v6/labels/hitter_px.json'))
    if k in TR: return sorted(r['t'] for r in TR[k])
    if k not in V11['hits']:   # no hit labels: whole video in 3 s steps (labellers mark frames between rallies)
        return [float(t) for t in range(5,int(meta(k).duration_ms/1000)-5,3)]
    return sorted(h['t'] for h in V11['hits'][k] if h['status'] in ('reviewed_sure','reviewed_unsure'))
def src(k):
    for s in (f'{PL}/newvids/{k}/source.mp4',f'{rt.H}/train_v4/inputs/sources/{k}.mp4',f'/Volumes/T7/RallyIQ_training/videos/train_v11_src/{k}.mp4',f'{art(k)}/source.mp4'):
        if os.path.exists(s): return s
def save(t,path): open(path,'w').write(t.model_dump_json())
