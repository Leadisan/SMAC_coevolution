"""Coordinate an immediate kill without wasting shots; retain the old plan outside a bound volley."""
from itertools import combinations
from public import *

def plan(row,old,variant):
    foes=row['visible_enemies'];us=row['allies'];items=[]
    for e,v in foes.items():
        elig=[a for a,u in us.items() if u[4]<=8 and legal(row,a,e) and (old[idx(a)]>=6 or variant in ('finish_idle','second_volley','clear_shot'))]
        bound=[a for a in elig if old[idx(a)]==6+idx(e)];already=sum(damage(us[a],v) for a in bound)
        if already>=total(v) or not elig:continue
        danger=sum(gap(v,u)<1. for u in us.values())
        for n in range(1,len(elig)+1):
            for group in combinations(elig,n):
                dd=sum(damage(us[a],v) for a in group);beta=1.65 if variant=='second_volley' and n>=2 else 1.
                if dd*beta<total(v)-.01:continue
                replaced=[a for a in group if a not in bound]
                if not replaced:continue
                sacrificed=0.
                for a in replaced:
                    orig=old[idx(a)]-6;prior=f'e{orig}'
                    if prior in foes:
                        remaining=total(foes[prior]);baseline=sum(damage(u,foes[prior]) for b,u in us.items() if old[idx(b)]==6+idx(prior) and u[4]<=8 and legal(row,b,prior))
                        if remaining<=baseline:sacrificed+=3.
                    elif old[idx(a)] in DELTA:sacrificed+=.38
                score=(6. if dd>=total(v) else 2.1)+.5*min(danger,3)+.55*(v[0]==4)-sacrificed-.10*len(replaced)-.002*(dd-total(v))-.13*n
                items.append((score,-len(replaced),e,group))
    best=max(items,default=None)
    if not best or best[0]<2.:return old,None
    score,_,e,group=best;out=list(old)
    for a in group:out[idx(a)]=6+idx(e)
    return out,dict(target=e,members=group,score=round(score,3))

class TeamPolicy:
    def __init__(self,variant):self.variant=variant;self.base=expanded_switch.TeamPolicy('expanded_switch')
    def act(self,payload,base_actions):
        old=self.base.act(payload,base_actions);out,meta=plan(to_row(payload),old,self.variant);self.telemetry={'window':meta};return out
