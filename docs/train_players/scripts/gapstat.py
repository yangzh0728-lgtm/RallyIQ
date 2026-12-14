"""gapstat.py NAME: per doubles video, during labelled rally windows: fraction of frames with 4 observed players, slot gap lengths."""
import sys,os,json,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
TR=json.load(open(f'{base.rt.H}/train_v6/labels/hitter_px.json'))
name=sys.argv[1]
for k in base.DEV:
    T=json.load(open(f'{base.PL}/tracks/{name}/{k}.json')); fps=T.get('fps') or (29.97 if '0906' in k else 59.94)
    ts=sorted(r['t'] for r in TR[k]); win=[]
    for t in ts:
        if win and t-win[-1][1]<3: win[-1][1]=t
        else: win.append([t,t])
    inwin=lambda f: any(a-1<=f/fps<=b+1 for a,b in win)
    F=[f for f in T['frames'] if inwin(f['frame'])]
    obs=[sum(1 for p in f['players'] if not p.get('interpolated')) for f in F]
    anyb=[len(f['players']) for f in F]
    print(k,'frames',len(F),'4obs %.3f'%np.mean([o>=4 for o in obs]),'4any %.3f'%np.mean([o>=4 for o in anyb]),'mean obs %.2f'%np.mean(obs))
