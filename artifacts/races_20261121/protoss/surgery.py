"""Change exactly the first differing unit command; use the original controller thereafter."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous
import anchor,pathing,fan
class TeamPolicy:
    def __init__(self,variant):
        flavor,arm=variant.split('_',1);self.flavor=flavor;self.base=previous.TeamPolicy();self.used=False
        impl={'tether':anchor,'unblock':pathing,'fan':fan,'openlane':pathing}[arm]
        self.candidate=impl.TeamPolicy(arm)
    def act(self,payload,base_actions):
        b=self.base.act(payload,base_actions)
        self.telemetry={'injected':False}
        if self.flavor=='one' and self.used:return b
        c=self.candidate.act(payload,base_actions)
        if c==b:return b
        if self.used:return c
        self.used=True
        ids=[i for i in range(len(b)) if c[i]!=b[i]]
        i=ids[0]
        self.telemetry=dict(injected=True,actor='u'+str(i),original=b[i],new=c[i],simultaneous=len(ids))
        if self.flavor=='one':
            result=b.copy();result[i]=c[i];return result
        assert self.flavor=='omit'
        result=c.copy();result[i]=b[i];return result
