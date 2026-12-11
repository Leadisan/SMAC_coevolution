"""Conditional release of the covered withdrawal policy after its first actionable opportunity."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from micro import previous
from cover_features import features
from handoff_features import accept
import anchor
sys.path.insert(0,str(HERE.parents[1]/'curriculum_20261120/group'))
from group_policy import to_row
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.cover=anchor.TeamPolicy('tether');self.verdict=None;self.model=json.loads((HERE/'cover_model.json').read_text())['selection'];self.prior={}
    def act(self,payload,base_actions):
        if self.verdict is not None:
            ords=(self.cover if self.verdict else self.base).act(payload,base_actions);self.telemetry={'released':self.verdict};return ords
        b=self.base.act(payload,base_actions);c=self.cover.act(payload,base_actions);r=to_row(payload);self.telemetry={'released':None}
        if b!=c:
            i=next(j for j in range(5) if b[j]!=c[j]);a='u'+str(i);f=features(r,self.prior,a,b[i],c[i]);self.verdict=accept(self.model['rule'],f)
            self.telemetry=dict(released=self.verdict,actor=a,features=f)
        self.prior=r['allies'];return c if self.verdict else b
