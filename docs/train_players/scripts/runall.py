"""runall.py NAME [k=v ...]: replay tracking for DEV+HELD with tracker/config overrides -> tracks/NAME/"""
import sys,os,json; sys.path.insert(0,os.path.dirname(__file__)); import base
from multiprocessing import Pool
name=sys.argv[1]; ov={a.split('=',1)[0]:json.loads(a.split('=',1)[1]) for a in sys.argv[2:]}
os.makedirs(f'{base.PL}/tracks/{name}',exist_ok=True)
def w(k):
    t,r=base.run_tracking(k,**ov); base.save(t,f'{base.PL}/tracks/{name}/{k}.json'); return k,r.match_format
if __name__=='__main__':
    with Pool(int(os.environ.get('NP',3))) as p:
        for k,f in p.imap_unordered(w,base.DEV+base.HELD+base.HELD2): print(k,f,flush=True)
