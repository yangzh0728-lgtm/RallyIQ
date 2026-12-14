"""parse_labels.py: labels/raw/*.txt + labels/id_items.json -> labels/id_labels.json"""
import json,glob,re,os
PL='/Volumes/T7/RallyIQ_training/players'
items={r['sheet']:r for r in json.load(open(f'{PL}/labels/id_items.json'))}
out=[];bad=[]
DUP={'own_20260324_0241_f008112.jpg':{7:5},'own_20260324_0241_f008286.jpg':{4:5},'own_20260324_0241_f008352.jpg':{10:3},'own_20260324_0241_f012276.jpg':{6:4,12:5},'own_20260320_0239_f023834.jpg':{6:7},
     'own_20260302_01_f004246.jpg':{7:3,4:6},'own_20260302_01_f006572.jpg':{5:4},'own_20260302_01_f006612.jpg':{4:5},'own_20260302_01_f006758.jpg':{5:2},'own_20260302_01_f006896.jpg':{6:1},'own_20260312_01k_f018690.jpg':{3:2}}  # dup box -> player box (from reviewer notes)
def nums(s):
    return [int(x) for x in re.findall(r'\d+',s.split('(')[0])] if s.strip()!='-' else []
for fp in sorted(glob.glob(f'{PL}/labels/raw/*.txt')):
    for line in open(fp):
        if '|' not in line: continue
        parts=[p.strip() for p in line.split('|')]
        sheet=parts[0]; f={p.split(':',1)[0].strip():p.split(':',1)[1].strip() for p in parts[1:] if ':' in p}
        it=items.get(sheet)
        if not it: bad.append(line); continue
        D={d['n']:d for d in it['dets']}
        pl=[];unsure=False
        for half in ('near','far'):
            for tok in re.split(r'[,\s]+',f.get(half,'-')):
                if not tok or tok=='-': continue
                m=re.match(r'(\d+)(\?)?',tok)
                if not m: continue
                n=int(m.group(1)); unsure|=bool(m.group(2))
                if n in D: pl.append({'n':n,'half':half,'bbox':D[n]['bbox'],'unsure':bool(m.group(2))})
        dm=dict(DUP.get(sheet,{}))
        for a,b in re.findall(r'box (\d+) duplicates (?:far |near )?player (\d+)',f.get('note','')): dm.setdefault(int(a),int(b))
        for a,b in re.findall(r'(?:orange )?(\d+) duplicates (?:far |near )?player (\d+)',f.get('note','')): dm.setdefault(int(a),int(b))
        for p in pl:
            p['alt']=[D[a]['bbox'] for a,b in dm.items() if b==p['n']]
        pl=[p for p in pl if p['n'] not in dm]
        miss=[]
        ms=f.get('missing','-')
        if ms!='-':
            for seg in ms.split(';'):
                seg=seg.strip().lower()
                if seg.startswith('near'): miss.append('near')
                elif seg.startswith('far'): miss.append('far')
                elif seg: bad.append('missing? '+line)
        out.append({'key':it['key'],'frame':it['frame'],'sheet':sheet,'players':pl,'missing':miss,'partial':f.get('partial','-'),'note':f.get('note','-')})
json.dump(out,open(f'{PL}/labels/id_labels.json','w'),indent=0)
print(len(out),'labelled frames;',sum(len(r['missing']) for r in out),'missing;','bad lines',len(bad))
for b in bad[:10]: print(' BAD',b.strip()[:200])
from collections import Counter
print(Counter(len(r['players'])+len(r['missing']) for r in out))
