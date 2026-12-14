"""mine_ft2.py: shuttle training data from the 6 new train_v11 videos (not the 2 shuttle-test ones, 7697/0310_06):
easy positives = production track points on smooth hit-to-hit flights between reviewed hits (<= 2.5 s apart);
hard candidates = 1-8 frame gaps inside those flights, position from a quadratic fit (to be read by Claude).
-> ckpt/ft3/own_new.json [{id,video,fps,key,labels{frame:[x,y]}}], ckpt/ft3/hp_unused.json [{id,k,frame,x,y,gap}]"""
import json,os,random,numpy as np
V='/Users/mac/Desktop/RallyIQ/train_v11/inputs/new_runs'
L=json.load(open('/Volumes/T7/RallyIQ_training/train_v11/labels/v11_new.json'))['hits']
KEYS=['own_20250820_7695','own_20250820_7696','own_20250820_7698','own_20260302_06','own_20260310_03','own_20260906_0623']
own=[]; hp=[]
for k in KEYS:
    S=json.load(open(f'{V}/{k}/shuttle.json')); fps=json.load(open(f'{V}/{k}/probe.json'))['fps']
    det={p['frame']:(round(p['x'],1),round(p['y'],1)) for p in S['points'] if p.get('source','detected')=='detected'}
    pos=sorted(h['t'] for h in L[k] if h['status'] in('reviewed_sure','reviewed_unsure'))
    nfl=0
    for a,b in zip(pos,pos[1:]):
        if b-a>2.5: continue
        fr=list(range(round(a*fps)-4,round(b*fps)+5)); have=[f for f in fr if f in det]
        lab={}
        for i,f in enumerate(have):
            # near a contact the path bends, so a point also passes when its one-sided neighbours (left or right) fit it
            for nb in ([g for g in have[max(0,i-4):i+5] if g!=f],[g for g in have[max(0,i-5):i] ],[g for g in have[i+1:i+6]]):
                if len(nb)<4 or max(abs(g-f) for g in nb)>12: continue
                T=np.array(nb,float); X=np.array([det[g][0] for g in nb]); Y=np.array([det[g][1] for g in nb])
                if np.hypot(np.polyval(np.polyfit(T,X,2),f)-det[f][0],np.polyval(np.polyfit(T,Y,2),f)-det[f][1])<=5: lab[f]=det[f]; break
        for p,q in zip(have,have[1:]):
            g=q-p-1
            if not 1<=g<=8*round(fps/30): continue
            Lf=[f for f in have if f<=p][-4:]; Rf=[f for f in have if f>=q][:4]
            T=np.array(Lf+Rf,float); X=np.array([det[f][0] for f in Lf+Rf]); Y=np.array([det[f][1] for f in Lf+Rf]); deg=2 if len(T)>=5 else 1
            cx,cy=np.polyfit(T,X,deg),np.polyfit(T,Y,deg)
            step=round(fps/30)
            for f in range(p+1,q):
                if (f-p)%step: continue   # one per 30 fps frame
                hp.append({'k':k,'frame':f,'x':float(np.polyval(cx,f)),'y':float(np.polyval(cy,f)),'gap':g})
        if len(lab)>=5:
            own.append({'id':f'{k}@{a:.2f}','video':os.path.realpath(f'{V}/{k}/source.mp4'),'fps':fps,'key':k,'labels':{str(f):v for f,v in lab.items()},'hp':[]}); nfl+=1
    print(k,'flights',nfl,'easy pts',sum(len(o['labels']) for o in own if o['key']==k),'hard',sum(h['k']==k for h in hp))
random.Random(12).shuffle(hp)
for i,o in enumerate(hp): o['id']=i
json.dump(own,open('ckpt/ft3/own_new.json','w')); json.dump(hp,open('ckpt/ft3/hp_unused.json','w'))
print('total flights',len(own),'hard',len(hp))
