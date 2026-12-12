"""dbg.py KEY F0 F1: print candidates + pair costs + assignment per frame in [F0,F1]"""
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(__file__)); import base
from rallyiq.perception.players import tracker as TK
k=sys.argv[1]; f0,f1=int(sys.argv[2]),int(sys.argv[3])
orig=TK.PlayerTracker._best_assignment
def ba(self,cands,sides,frame,cal,never):
    r=orig(self,cands,sides,frame,cal,never)
    if f0<=frame<=f1 and self.doubles:
        print('frame',frame)
        for si,s in enumerate(self.slots): print('  slot',s.player_id,'pos',None if s.pos is None else np.round(s.pos,2),'missed',s.missed(frame))
        for ci,c in enumerate(cands[:self.cfg.max_doubles_candidates]):
            print('  cand',ci,np.round(c.foot_court,2),'score %.2f'%c.player_score,'costs',[round(self._pair_cost(s,c,frame,cal),2) for s in self.slots])
        print('  ->',r)
    return r
TK.PlayerTracker._best_assignment=ba
t,r=base.replay.replay(k,'auto')
