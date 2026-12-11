from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/specialist'))
sys.path.insert(0,str(HERE))
from giant_cover_switch import TeamPolicy as Incumbent
import choices
class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent('giant_cover_switch')
        self.variant=variant
        self.tree=json.loads((HERE/'tree.json').read_text()) if variant=='learned' else None
        self.step=0;self.bound=None;self.skill=None;self.tried=False;self.telemetry={}
    def act(self,payload,base):
        self.step+=1;orders=self.base.act(payload,base)
        if self.tried:return orders
        f=choices.compact(payload['state'],orders,self.step)
        if self.bound is None:
            self.bound=choices.first_window(f)
            if self.bound is None:return orders
            self.skill=choices.choose(self.tree,self.bound['features']) if self.tree is not None else self.variant
        self.telemetry={'binding':self.bound,'skill':self.skill,'changed':False}
        if self.skill=='control':
            self.tried=True
        elif self.step==self.bound['step']+int(self.skill[5]):
            self.tried=True
            pair=choices.action(f,self.bound,int(self.skill[1]),int(self.skill[3]))
            if pair:
                i,c=pair;self.telemetry.update(changed=c!=orders[i],actor=i,old=orders[i],new=c)
                orders=orders.copy();orders[i]=c
        return orders
