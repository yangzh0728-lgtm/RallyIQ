"""teamcons.py NAME...: share of 4-player frames where both teams sit on one half each (P1,P3 vs P2,P4)."""
import sys,os,json; sys.path.insert(0,os.path.dirname(__file__)); import base
def cons(T):
    ok=n=0
    for f in T['frames']:
        h={p['player_id']:(p['foot_court'][1]>6.7) for p in f['players'] if p.get('foot_court')}
        if len(h)<4: continue
        n+=1; ok+= h['P1']==h['P3'] and h['P2']==h['P4'] and h['P1']!=h['P2']
    return ok,n
if __name__=='__main__':
    for name in sys.argv[1:]:
        r=[cons(json.load(open(f'{base.PL}/tracks/{name}/{k}.json'))) for k in base.DEV+base.HELD+base.HELD2]
        print(name,' '.join(f'{k[-7:]}:{o/max(n,1):.3f}' for k,(o,n) in zip(base.DEV+base.HELD+base.HELD2,r)))
