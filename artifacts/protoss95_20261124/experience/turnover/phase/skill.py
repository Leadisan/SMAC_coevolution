from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
import json
HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=spec_from_file_location(name,path);m=module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('phased_native_turnover',HERE.parent/'skill.py')
hazard=load('turnover_public_life_risk',HERE.parent/'hazard.py')
params=json.loads((HERE.parent/'hazard_weights.json').read_text())
ARMS=base.ARMS;choice=base.choice
def bind(f,history):
    b=base.bind(f)
    if b is None:return None
    x=hazard.row(f,history,b['vulnerable'])
    if x is None:return None
    p=hazard.predict(params,x)
    if p<.5:return None
    b['features']['hazard']=round(p,3)
    return b
def first(trace):
    return next((b for j,f in enumerate(trace) if (b:=bind(f,trace[max(0,j-3):j]))),None)
def act_bound(f,b,mode):return base.act_bound(f,b,mode)
class TeamPolicy:
    def __init__(self,variant):
        self.original=base.clock.TeamPolicy('shot_history_safe');self.step=0;self.bound=None;self.history=[];self.mode=variant;self.selected=variant;self.telemetry={}
        self.tree=json.loads((HERE/'tree.json').read_text()) if variant=='turnover_tree' else None
    def act(self,payload,inc):
        out=self.original.act(payload,inc);self.step+=1
        if self.bound and self.step>self.bound['step']+2:self.telemetry={};return out
        f=base.compact(payload['state'],out,self.step)
        if self.bound is None:
            self.bound=bind(f,self.history)
            if self.bound:
                self.selected=choice.choose(self.tree,self.bound['features']) if self.tree else self.mode
        self.history=([*self.history,f])[-3:]
        if not self.bound:self.telemetry={};return out
        moves=act_bound(f,self.bound,self.selected);self.telemetry={'binding':self.bound,'selected':self.selected,'orders':moves}
        if moves:
            out=out.copy()
            for k,v in moves.items():out[choice.ix(k)]=v
        return out
