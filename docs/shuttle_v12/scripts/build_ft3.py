"""build_ft2.py HP2_DECISIONS.json -> ckpt/ft3/spec.json: v6 spec (own train/val, TrackNet rehearsal) + new-video flights
(train_v11 videos 7695/7696/7698/0302_06/0310_03/0623; never the shuttle-test videos 7697/0310_06 or 0529_0005/7/9; qa6
never used) with accepted hard positives. New flights: all flights holding an accepted hard positive + a random share of
the rest, capped at NEWMAX flights (memory: frames are decoded into RAM at 512x288)."""
import json,sys,random,os
NEWMAX=int(os.environ.get('NEWMAX','140'))
S=json.load(open('/Users/mac/Desktop/RallyIQ/train_v6/ckpt/b/spec.json'))
own=json.load(open('ckpt/ft3/own_new_nc.json')); C={c['id']:c for c in json.load(open('ckpt/ft2/hp_cands.json'))}
D=json.load(open(sys.argv[1]))  # {id: verdict}
acc=[C[int(i)] for i,v in D.items() if v=='accept' and int(i) in C]
by={}
for c in acc: by.setdefault(c['k'],[]).append(c)
pick=[]; rest=[]
for x in own:
    k=x['key']; fps=x['fps']; a,b=float(x['id'].split('@')[1]),None
    fr=sorted(int(f) for f in x['labels']); lo,hi=fr[0]-10,fr[-1]+10
    hp=[c for c in by.get(k,[]) if lo<=c['frame']<=hi]
    if hp:
        for c in hp: x['labels'][str(c['frame'])]=[round(c['x'],1),round(c['y'],1)]
        x['hp']=[c['frame'] for c in hp]; pick.append(x)
    else: rest.append(x)
random.Random(12).shuffle(rest); new=pick+rest[:max(0,NEWMAX-len(pick))]
# hold out the last 25% of each new video's flights (by time) for validation, as v6 did
val=[]; tr=[]
for k in sorted({x['key'] for x in new}):
    xs=sorted([x for x in new if x['key']==k],key=lambda x:float(x['id'].split('@')[1])); n=len(xs); cut=int(0.75*n)
    tr+=xs[:cut]; val+=xs[cut:]
S['own']['train']+=tr; S['own']['val']+=val
json.dump(S,open('ckpt/ft3/spec.json','w'))
print('accepted hp',len(acc),'new flights',len(new),'(with hp',len(pick),') train',len(tr),'val',len(val))
for s in S['own']: print(s,len(S['own'][s]),'flights',sum(len(x['labels']) for x in S['own'][s]),'labels',sum(len(x['hp']) for x in S['own'][s]),'hp')
