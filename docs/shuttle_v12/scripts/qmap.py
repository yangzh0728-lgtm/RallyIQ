"""Quantile-map ft2 candidate scores onto base's distribution (same windows of the 17 videos) -> cands_ft2q_t30."""
import json,os,numpy as np
B='/Users/mac/Desktop/RallyIQ/train_v5/inputs/cands'; F='ckpt/cands_ft2'
a=[];b=[]
keys=[n for n in os.listdir(F) if n.endswith('.json') and not n.startswith('.')]
for n in keys:
    fb=json.load(open(f'{B}/{n}'))['frames']; f2=json.load(open(f'{F}/{n}'))['frames']
    for f,v in f2.items():
        if f in fb and v['candidates'] and fb[f]['candidates']:
            a.append(max(c[2] for c in fb[f]['candidates'])); b.append(max(c[2] for c in v['candidates']))
    # frames ft2 has but base lacks are below base's 0.1 floor
a=np.sort(a); b=np.sort(b); q=np.linspace(0,1,201); qa=np.quantile(a,q); qb=np.quantile(b,q)
print('pairs',len(a),'base q10/50/90',np.quantile(a,[.1,.5,.9]).round(3),'ft2',np.quantile(b,[.1,.5,.9]).round(3))
os.makedirs('ckpt/cands_ft2q_t30',exist_ok=True)
for n in keys:
    d=json.load(open(f'{F}/{n}'))
    fr={}
    for f,v in d['frames'].items():
        cs=[[x,y,float(np.interp(s,qb,qa))] for x,y,s in v['candidates']]; cs=[c for c in cs if c[2]>=0.3]
        if cs: fr[f]={**v,'candidates':cs}
    d['frames']=fr; json.dump(d,open(f'ckpt/cands_ft2q_t30/{n}','w'))
json.dump({'qb':qb.tolist(),'qa':qa.tolist()},open('ckpt/ft2/qmap.json','w'))
