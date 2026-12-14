"""runbase.py NAME [k=v ...]: replay tracking for DEV (+0302_06 if dump) with tracker overrides -> tracks/NAME/<key>.json"""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(__file__)); import base
name=sys.argv[1]; ov={}
for a in sys.argv[2:]:
    k_,v=a.split('='); ov[k_]=json.loads(v)
os.makedirs(f'{base.PL}/tracks/{name}',exist_ok=True)
for k in base.DEV:
    t,r=base.replay.replay(k,'auto',**ov); base.save(t,f'{base.PL}/tracks/{name}/{k}.json'); print(k,r.match_format,flush=True)
