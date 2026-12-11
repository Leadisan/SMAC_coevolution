"""Test the identified first-action witness: move ONE Hydralisk's ready shot to a nearby one-shot enemy."""
from cycle_policy import *
from shoot import Predictor,shot_features
from hands import thin
import numpy as np
class Finisher:
    needs_base=False
    def __init__(self,name):
        _,self.form,seed=name.split('_');self.model=Predictor(int(seed));self.base=Old('forecast');self.t=0;self.rest=0;self.seen={};self.memory=None;self.prev=[0]*5
    def act(self,s,old):
        base,log=self.base.act(s,None);aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];r=s['relations'];al={a:thin(u) for a,u in aa.items()};en={e:thin(w) for e,w in ee.items()};prior=self.prev;self.prev=base.copy();prev_a,prev_e=self.memory or (al,en);self.memory=al,en;self.t+=1
        if self.rest>0:self.rest-=1;return base,log
        if not ee or self.form!='full' and len(aa)>3:return base,log
        elig=[];fx=[]
        for e,w in ee.items():
            if typ(w)==BANE and w['health']>11.9 or w['health']>12.05 or e in self.seen:continue
            # Only intervene when the dying enemy can damage a friendly soon, and another legal target competes for the same shot.
            threatened=[b for b,u in aa.items() if r[b][e]['distance']<RADIUS[typ(w)]+1.7]
            if not threatened:continue
            credited=[b for b in aa if base[index(b)]==attack(e) and typ(aa[b])==HYDRA and aa[b]['weapon_cooldown_loops']<=7]
            if credited and self.form not in ('last','double'):continue
            for a,u in aa.items():
                j=index(a)
                if typ(u)!=HYDRA or base[j]==attack(e) or not r[a][e]['smac_attack_available'] or u['weapon_cooldown_loops']>8:continue
                if self.form=='weak' and u['health']>35 and u['health_lost_since_previous_decision']<8:continue
                if self.form!='full' and base[j]<6:continue
                elig.append((a,e,threatened,credited));fx.append(shot_features(self.t-1,al,en,a,attack(e),prior[j],prev_a,prev_e))
        if not elig:return base,log
        pool=[]
        for (a,e,th,cr),prob in zip(elig,self.model.probs(fx)):
            j=index(a);u=aa[a];w=ee[e];k=typ(w);rdy=u['weapon_cooldown_loops'];nc=sum(r[b][e]['in_enemy_weapon_range'] is True for b in aa);danger=sum(r[a][f]['in_enemy_weapon_range'] is True for f in ee)
            dose=.5*(90-u['health'])/90+.13*danger+.2*min(nc,2)+.20*(a in th)-.11*rdy/8+.25*(k==BANE)
            if self.form=='last' and cr and u['health']>25:continue
            if prob<(.45 if self.form=='double' else .6):continue
            score=float(prob)+dose-.12*len(cr);pool.append((score,a,e,float(prob)))
        if not pool:return base,log
        _,a,e,p=max(pool);self.seen[e]=self.t;self.rest=3;out=base.copy();out[index(a)]=attack(e);self.prev=out.copy()
        return out,dict(executor=a,one_shot_target=e,p_release=round(p,3),baseline=base,scope=self.form)
