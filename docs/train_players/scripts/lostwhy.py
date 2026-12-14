"""lostwhy.py NAME: in rally windows, frames with <4 observed tracked players: is there an unassigned on-court det?"""
import sys,os,json,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
from covmetric import iou
TR=json.load(open(f'{base.rt.H}/train_v6/labels/hitter_px.json'))
name=sys.argv[1]
for k in base.DEV:
    T=json.load(open(f'{base.PL}/tracks/{name}/{k}.json')); fps=29.97 if '0906' in k else 59.94
    d=np.load(f'{base.rt.B}/dumps/{k}.npz'); fr=d['frame']; bb=d['bbox']; sc=d['score']; kp=d['kps']
    cal=base.replay.calib(k)
    ts=sorted(r['t'] for r in TR[k]); win=[]
    for t in ts:
        if win and t-win[-1][1]<3: win[-1][1]=t
        else: win.append([t,t])
    c={'short':0,'unassigned_oncourt':0,'none':0}; scs=[]
    for f in T['frames']:
        if not any(a-1<=f['frame']/fps<=b+1 for a,b in win): continue
        obs=[p for p in f['players'] if not p.get('interpolated')]
        if len(obs)>=4: continue
        c['short']+=1
        H=np.array(cal.segment_for(f['frame']).homography)
        found=False
        for i in np.where(fr==f['frame'])[0]:
            if any(iou(bb[i],p['bbox'])>.5 for p in obs): continue
            a=kp[i][15:17]; foot=a[:,:2].mean(0) if a[:,2].min()>.3 else np.array([(bb[i][0]+bb[i][2])/2,bb[i][3]])
            q=H@np.r_[foot,1]; x,y=q[:2]/q[2]
            if -1<x<7.1 and -2<y<15.4: found=True; scs.append(float(sc[i]))
        c['unassigned_oncourt' if found else 'none']+=1
    print(k,c,'scores of unassigned on-court dets: median %.2f'%(np.median(scs) if scs else -1), 'frac<0.4 %.2f'%(np.mean(np.array(scs)<.4) if scs else -1))
