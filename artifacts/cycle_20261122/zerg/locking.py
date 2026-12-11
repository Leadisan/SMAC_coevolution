"""Hydralisk target retention. Compare identity and timing of one actor while four others keep their original policy."""
from macros import *
from math import dist
import numpy as np
def traits(s,base,role):
    a,_,e=role;u=s['allies'][a];w=s['visible_enemies'][e];r=s['relations'];aa={k:v for k,v in s['allies'].items() if v['alive']};ee=s['visible_enemies']
    threats=sum(r[a][f]['in_enemy_weapon_range'] is True for f in ee);support=sum(r[b][e]['smac_attack_available'] for b in aa if b!=a);old=base[index(a)]
    return encode(s)+[u['health']/90,u['weapon_cooldown_loops']/10,w['health']/90,r[a][e]['distance']/6,threats,support,int(r[a][e]['smac_attack_available']),int(r[a][e]['in_weapon_range'] is True),int(old==attack(e)),int(old>=6),int(old==1),int(typ(w)==BANE),int(typ(w)==HYDRA),sum(v['health'] for b,v in aa.items() if b!=a)/100,min((r[a][f]['distance']-RADIUS[typ(v)] for f,v in ee.items() if f!=e),default=9)/5]
class DurationPulse:
    def __init__(self,base,role,limit,early=False):
        self.base=base;self.role=role;self.limit=limit;self.t=0;self.early=early;self.last=None;self.ended=False
    def act(self,s,old):
        out,log=self.base.act(s,None);return self.intervene(s,out,log)
    def intervene(self,s,out,log):
        a,_,e=self.role
        if self.ended or self.t>=self.limit or not s['allies'][a]['alive'] or e not in s['visible_enemies']:self.ended=True;return out,log
        cd=s['allies'][a]['weapon_cooldown_loops']
        if self.early and self.last is not None and cd>max(0,self.last-8)+.26:self.ended=True;return out,log
        self.last=cd;self.t+=1;x,valid=perform(s,out,'release',self.role,self.t-1)
        return x,dict(bound_hydra=a,target=e,t=self.t,term=self.limit,base=out)
class ReleaseGate:
    needs_base=False
    def __init__(self,name):
        import json
        self.form=name.split('_')[1];seed=name.split('_')[2];self.base=Old('forecast');self.gate=None;self.used=False;self.steps=0;self.model=None
        if self.form not in ('one','four','fired'):self.model=json.loads((Path(__file__).parent/f'lock_model_{seed}.json').read_text())
    def act(self,s,old):
        base,log=self.base.act(s,None);self.steps+=1
        if self.gate:return self.gate.intervene(s,base,log)
        if self.used or not s['visible_enemies']:return base,log
        n=sum(v['alive'] for v in s['allies'].values())
        if self.form in ('one','four','fired','end') and n>3:return base,log
        role=bind(s,'release')
        if not role:return base,log
        x=traits(s,base,role);a,_,e=role
        if self.form in ('one','four','fired'):
            if s['allies'][a]['weapon_cooldown_loops']>7:return base,log
            dur={'one':1,'four':4,'fired':3}[self.form]
        else:
            vals={}
            for key,rules in self.model['models'].items():
                votes=[]
                for tree in rules:
                    k=0
                    while isinstance(tree[k],list):
                        j,v,l,r=tree[k];k=l if x[j]<=v else r
                    votes.append(tree[k])
                vals[int(key)]=np.mean(votes)-.35*np.std(votes)
            dur=max(vals,key=vals.get)
            if vals[dur]<(.07 if self.form=='sure' else .025):return base,log
        self.used=True;self.gate=DurationPulse(self.base,role,dur,early=self.form=='fired' or dur==3)
        return self.gate.intervene(s,base,log)
