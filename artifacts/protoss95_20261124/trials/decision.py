"""Runtime decisions shared with the offline paired-data fitter."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from itertools import combinations
import json
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE='giant_cover_switch'
def read(p):return json.loads(p.read_text())
def take(node,f):
    while 'branch' in node:
        node=node['left'] if f[node['branch']]<=node['at'] else node['right']
    return node['arm']
def opening(own,foes):
    points=[u[1] for u in own.values()]
    gaps=[math.dist(x,y) for x,y in combinations(points,2)]
    return dict(giants=sum(u[0]==4 for u in own.values()),stalkers=sum(u[0]==74 for u in own.values()),
        melee=sum(u[0]==73 for u in own.values()),diameter=max(gaps,default=0),visible=len(foes),
        isolation=max((min(math.dist(p,q) for j,q in enumerate(points) if j!=i) for i,p in enumerate(points)),default=0) if len(points)>1 else 0,
        first_contact=min((math.dist(p,u[1]) for p in points for u in foes.values()),default=30.))
def first_change(own,foes,base,candidate,step):
    actors=[i for i,(b,c) in enumerate(zip(base,candidate)) if b!=c]
    i=actors[0];a='u'+str(i);u=own[a]
    ki=u[0]
    new=candidate[i];old=base[i]; target='e'+str(new-6)
    others=[v for k,v in own.items() if k!=a]
    f=opening(own,foes)
    f.update(actor_type=ki,actor_hp=(u[2]+u[3])/{4:350,73:150,74:160}[ki],actor_cd=u[4],
        health_balance=sum(v[2]+v[3] for v in own.values())-sum(v[2]+v[3] for v in foes.values()),
        actor_nearest=min((math.dist(u[1],v[1]) for v in foes.values()),default=30),
        allies_near=sum(math.dist(u[1],v[1])<6 for v in others),stage=step,living=len(own),changed=len(actors),
        oldkind=(0 if old==1 else 1 if old<6 else 2),newkind=(0 if new==1 else 1 if new<6 else 2),
        target_hp=(foes[target][2]+foes[target][3] if target in foes else -1),
        already_firing=sum(act==new for j,act in enumerate(base) if i!=j) if new>=6 else 0)
    return f
def slim(units):
    return {k:[u.get(v) for v in ('unit_type_id','position','health','shield','weapon_cooldown_loops')]
            for k,u in units.items() if u.get('alive',True)}
def child(name):
    lock=read(HERE/'arms'/(name+'.json'));spec=spec_from_file_location('learned_child_'+name,ROOT/lock['module'])
    mod=module_from_spec(spec);spec.loader.exec_module(mod);return mod.TeamPolicy(lock['variant'])
class TeamPolicy:
    def __init__(self,variant):
        self.model=read(HERE/'models'/(variant+'.json'))
        self.choice=None;self.base=None;self.other=None;self.step=0;self.telemetry={}
    def act(self,payload,base_actions):
        self.step+=1
        st=payload['state'];own=slim(st['allies']);foes=slim(st['visible_enemies'])
        if self.model['kind']=='opening':
            if self.choice is None:
                self.choice=take(self.model['tree'],opening(own,foes));self.other=child(self.choice)
            self.telemetry={'opening_selection':self.choice}
            return self.other.act(payload,base_actions)
        if self.base is None:self.base,self.other=child(BASE),child(self.model['challenger'])
        if self.choice==BASE:return self.base.act(payload,base_actions)
        if self.choice==self.model['challenger']:return self.other.act(payload,base_actions)
        b=self.base.act(payload,base_actions.copy());c=self.other.act(payload,base_actions.copy())
        if b==c:return b
        self.choice=take(self.model['tree'],first_change(own,foes,b,c,self.step))
        self.telemetry={'first_divergence':self.step,'selection':self.choice}
        return b if self.choice==BASE else c
