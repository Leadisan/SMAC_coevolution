"""Choose simultaneous native attacks by learnt release probability and marginal hit/kill value."""
from cycle_policy import *
from hands import thin
from shoot import Predictor,shot_features
import numpy as np
from functools import lru_cache
class Salvo:
    needs_base=False
    def __init__(self,name):
        _,family,seed=name.split('_')
        self.family=family;self.model=Predictor(int(seed));self.base=Old('forecast');self.t=0;self.ob=None;self.prior=[0]*5
    def act(self,s,unused):
        base,log=self.base.act(s,None);self.t+=1
        aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];al={a:thin(u) for a,u in aa.items()};en={e:thin(v) for e,v in ee.items()};prev_al,prev_en=self.ob or (al,en);self.ob=al,en
        if not ee:self.prior=base;return base,log
        actors=list(aa);es=list(ee);r=s['relations'];opts={};X=[];keys=[]
        for a in actors:
            j=index(a);old=base[j];opts[a]=[old]
            if typ(aa[a])==BANE:continue
            for e in es:
                if r[a][e]['smac_attack_available'] and attack(e)!=old:opts[a].append(attack(e))
            if self.family in ('edge','joint') and old in (2,3,4,5) and min(rr['distance'] for e,rr in r[a].items() if e in ee)<6.9:opts[a].append(1)
            for act in opts[a]:
                keys.append((a,act));X.append(shot_features(self.t-1,al,en,a,act,self.prior[j],prev_al,prev_en))
        if not X or all(len(v)==1 for v in opts.values()):self.prior=base;return base,log
        release=dict(zip(keys,self.model.probs(X)));dim=len(actors)
        @lru_cache(None)
        def payoff(e,assigned):
            if not assigned:return 0
            hp=ee[e]['health'];w=typ(ee[e]);dur=0
            p={0:1.}
            for idx,act in assigned:
                a=actors[idx];k=typ(aa[a]);d=r[a][e]['distance']
                prob=release.get((a,act),.85 if d<1.6 else .22)
                if act<6:prob*=.82
                damage=DAMAGE[k] if k!=BANE or w!=BANE else 20
                z={}
                for x,v in p.items():
                    z[x]=z.get(x,0)+v*(1-prob);z[x+damage]=z.get(x+damage,0)+v*prob
                p=z
                approach=0 if k==HYDRA else max(0,d-1)/SPEED[k]
                dur+=damage*max(0,1-.31*approach)*(.3 if k==BANE else .65)
            threat=(15 if w==LING else 28 if w==HYDRA else 40)*(1+.13*sum(r[a][e]['in_enemy_weapon_range'] is True for a in aa))
            val=0
            for x,prob in p.items():
                val+=prob*(min(hp,x)+threat*(x>=hp)+.35*threat*min(1,dur/max(1,hp-x))*(x<hp)+.13*min(max(0,hp-x),dur))
            return val
        def score(m):
            by={e:[] for e in es};cost=0
            for idx,(a,act) in enumerate(zip(actors,m)):
                j=index(a);old=base[j]
                if act>=6:e='e'+str(act-6)
                elif act==1:e=min(ee,key=lambda f:r[a][f]['distance'])
                else:continue
                by[e].append((idx,act))
                if act!=old:
                    cost+=1.2 if old>=6 else 3.5
                    if old<6 and act>=6:
                        d=r[a][e]['distance'];k=typ(aa[a]);cost+=1.1*max(0,d-RADIUS[k])
            return sum(payoff(e,tuple(group)) for e,group in by.items())-cost
        orig=tuple(base[index(a)] for a in actors);high=score(orig);best=orig
        for move in product(*(opts[a] for a in actors)):
            if move==orig:continue
            changed=sum(b!=c for b,c in zip(orig,move));starts=sum(b<6 and b!=c for b,c in zip(orig,move))
            if self.family=='bind' and (starts or changed>3) or self.family=='edge' and starts>1:continue
            v=score(move)
            if v>high+1e-5:best=move;high=v
        result=base.copy()
        for a,k in zip(actors,best):result[index(a)]=k
        self.prior=result
        if best!=orig:log={'speciality':'native_volley','original':base,'score_gain':round(high-score(orig),3),'base':log}
        return result,log
