"""parse_hits.py: labels/raw_hit/*.txt + labels/hit_items_<key>.json -> labels/hitter_new.json {key:[{t,frame,bbox,side,sure}]}
(only lines with a numbered hitter box; sure=no kept with sure False) + counts of nohit / none / unsure."""
import json,glob,re,os,collections
PL='/Volumes/T7/RallyIQ_training/players'
items={}
for p in glob.glob(f'{PL}/labels/hit_items_*.json'):
    for r in json.load(open(p)): items[r['sheet']]=r
out=collections.defaultdict(list); C=collections.Counter()
for fp in sorted(glob.glob(f'{PL}/labels/raw_hit/*.txt')):
    for line in open(fp):
        if '|' not in line: continue
        parts=[x.strip() for x in line.split('|')]; it=items.get(parts[0])
        if not it: C['bad']+=1; continue
        f={x.split(':',1)[0].strip():x.split(':',1)[1].strip() for x in parts[1:] if ':' in x}
        h=f.get('hitter','?'); sure=f.get('sure','no').startswith('y')
        if not re.fullmatch(r'\d+',h): C[h.split('-')[0]]+=1; continue
        D={d['n']:d for d in it['dets']}
        if int(h) not in D: C['badnum']+=1; continue
        out[it['key']].append({'t':it['t'],'frame':it['frame'],'bbox':D[int(h)]['bbox'],'side':f.get('half'),'sure':sure})
        C['box_sure' if sure else 'box_unsure']+=1
json.dump(out,open(f'{PL}/labels/hitter_new.json','w'),indent=0)
print(dict(C),{k:len(v) for k,v in out.items()})
