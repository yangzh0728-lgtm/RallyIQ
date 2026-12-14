"""covmetric.py TRACKS_DIR [KEYS..]: player coverage vs Claude labels (labels/id_labels.json).
per labelled frame: players = labelled dets (bbox) + missing players (half only).
 covered_det: a track box IoU>=.5 with the labelled det (any id). wrong_person: track boxes not on a labelled player
 (and not on a 'missing' player's half as an interpolated box). missing_filled: missing player whose half has an
 extra track box not matched to a labelled det."""
import sys,json,os
PL='/Volumes/T7/RallyIQ_training/players'
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0: return 0
    i=w*h; return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def evaluate(tdir,keys=None,lab=None):
    L=lab or json.load(open(f'{PL}/labels/id_labels.json')); tot={}; per={}
    cache={}
    for r in L:
        k=r['key']
        if keys and k not in keys: continue
        if k not in cache:
            T=json.load(open(f'{tdir}/{k}.json')); cache[k]={f['frame']:f['players'] for f in T['frames']}
        tp=cache[k].get(r['frame'],[]); c=per.setdefault(k,{})
        def add(x,n=1): c[x]=c.get(x,0)+n
        used=set()
        for p in r['players']:
            add('players')
            bx=[p['bbox']]+p.get('alt',[]); sc=lambda i:max(iou(tp[i]['bbox'],b) for b in bx)
            m=max((i for i in range(len(tp)) if i not in used),key=sc,default=None)
            if m is not None and sc(m)>=.5:
                used.add(m); add('covered'); add('covered_obs' if not tp[m].get('interpolated') else 'covered_interp')
            else: add('uncovered')
        for ms in r['missing']:
            add('missing')
            ex=[i for i in range(len(tp)) if i not in used and tp[i].get('side')==ms]
            if ex: used.add(ex[0]); add('missing_filled')
        extra=len(tp)-len(used)
        if extra: add('extra_boxes',extra)
        add('frames'); 
        if len(r['players'])+len(r['missing'])>=4 and all(i in used for i in range(len(tp))) and len(used)==4: add('all4')
    for c in per.values():
        for x,v in c.items(): tot[x]=tot.get(x,0)+v
    return tot,per
if __name__=='__main__':
    tot,per=evaluate(sys.argv[1],sys.argv[2:] or None)
    for k,c in per.items(): print(k,c)
    n=tot['players']+tot.get('missing',0)
    print('TOTAL',tot); print('coverage of all players %.3f  (labelled-det players %.3f)  extra boxes/frame %.3f  all4 %.3f'%((tot.get('covered',0)+tot.get('missing_filled',0))/n,tot.get('covered',0)/tot['players'],tot.get('extra_boxes',0)/tot['frames'],tot.get('all4',0)/tot['frames']))
