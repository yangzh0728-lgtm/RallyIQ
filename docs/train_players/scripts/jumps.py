"""jumps.py TRACKS_DIR [KEYS]: identity-jump proxy. For each slot, consecutive observed boxes <= 6 frames apart whose box
centre moves more than 0.5 body heights per 2 frames (or whose size changes > 1.6x) count as a jump (likely id swap)."""
import sys,os,json,numpy as np; sys.path.insert(0,os.path.dirname(__file__))
def jumps(T):
    last={}; n=0; ev=[]
    for f in T['frames']:
        for p in f['players']:
            if p.get('interpolated'): continue
            b=np.array(p['bbox']); q=last.get(p['player_id'])
            if q is not None and f['frame']-q[0]<=6:
                a=q[1]; ha=a[3]-a[1]; hb=b[3]-b[1]; dt=max((f['frame']-q[0])/2,1)
                dc=np.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)/max(min(ha,hb),1)/dt
                if dc>.5 or max(ha,hb)/max(min(ha,hb),1)>1.6: n+=1; ev.append((f['frame'],p['player_id']))
            last[p['player_id']]=(f['frame'],b)
    return n,ev
if __name__=='__main__':
    d=sys.argv[1]; keys=sys.argv[2:] or sorted(x[:-5] for x in os.listdir(d) if x.endswith('.json') and not x.startswith('._'))
    tot=0
    for k in keys:
        n,ev=jumps(json.load(open(f'{d}/{k}.json'))); tot+=n; print(k,n)
    print('TOTAL jumps',tot)
