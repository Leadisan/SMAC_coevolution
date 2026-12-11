"""Isolate the first joint option and a single actor in on-policy SC2 development episodes."""
from swarm_policy import Controller as Joint
from forecast import Policy as Original
class Controller:
    needs_base=False
    def __init__(self,name):
        self.mode=name.removeprefix('pulse_');self.primary=Joint('joint_focus')
        self.ref=Original('forecast');self.used=False
    def act(self,state,old):
        a,log=self.ref.act(state,old);b,recommend=self.primary.act(state,old)
        if self.used:
            return (b if self.mode=='delete' else a),log
        if a==b:return a,log
        self.used=True
        if self.mode=='delete':return a,log
        if self.mode=='first':return b,recommend
        out=a.copy()
        ids=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
        for i in ids:
            typ=state['allies']['u'+str(i)]['unit_type_id']
            if self.mode=='actor' or typ=={'hydra':107,'ling':105,'bane':9}.get(self.mode):
                out[i]=b[i]
                if self.mode=='actor':break
        return out,recommend
