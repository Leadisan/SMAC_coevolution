"""Separate the timing and role of the first changed action from subsequent committed calls."""
from risky_game import Controller as Chance
from forecast import Policy as Original
from candidate import HYDRA,LING,BANE,typ
class Controller:
    needs_base=False
    def __init__(self,name):
        self.variant=name.removeprefix('credit_');self.new=Chance('chance_early');self.old=Original('forecast');self.seen=False;self.used=None
    def act(self,s,_):
        x,log=self.old.act(s,None);y,nlog=self.new.act(s,None)
        if self.seen:return (y,nlog) if self.variant=='delete' else (x,log)
        if x==y:return x,log
        self.seen=True
        if self.variant=='delete':return x,log
        if self.variant=='first':return y,nlog
        actions=x.copy();kind={'hydra':HYDRA,'ling':LING,'bane':BANE}[self.variant]
        for i in range(5):
            if x[i]!=y[i] and typ(s['allies']['u'+str(i)])==kind:actions[i]=y[i]
        return actions,nlog
