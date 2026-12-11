"""A threatened front unit surrenders a firing window only while actually reloading."""
from rescue import Policy as Rescue
from candidate import *
class Policy:
    needs_base=False
    def __init__(self,arm):self.inner=Rescue('rescue_meet');self.arm=arm;self.prev={}
    def act(self,s,old):
        out,log=self.inner.act(s,old);foes=s['visible_enemies'];prior=self.prev;self.prev={e:xy(v) for e,v in foes.items()}
        if self.inner.left<=0 or self.inner.mark not in s['allies'] or not s['allies'][self.inner.mark]['alive'] or 'bane_screen' in log:return out,log
        a=self.inner.mark;u=s['allies'][a];r=s['relations'][a]
        if not foes or typ(u)!=HYDRA:return out,log
        cd=u['weapon_cooldown_loops'];j=index(a);t=min(foes,key=lambda e:r[e]['distance']+.055*foes[e]['health'])
        legal=[e for e,q in r.items() if q['smac_attack_available']];orig=out[j];p=xy(u)
        def near_future(e):
            q=xy(foes[e]);before=prior.get(e,q);vx,vy=q[0]-before[0],q[1]-before[1]
            forward=[q[0]+vx,q[1]+vy]
            return min(dist(p,q),dist(p,forward))
        if cd<=8 and legal:
            out[j]=attack(min(legal,key=lambda e:.75*r[e]['distance']+.08*foes[e]['health']))
        elif cd<=8 and any(r[e]['in_weapon_range'] is True or (self.arm=='guardfire_predict' and near_future(e)<=5.9) for e in foes):out[j]=1
        elif cd>8 and out[j] in (2,3,4,5):
            q=dirs(s,a)[out[j]];fr=xy(foes[t]);last=prior.get(t,fr)
            future=[fr[0]+fr[0]-last[0],fr[1]+fr[1]-last[1]]
            if dist(q,future)>6.3 and dist(p,future)<=5.9:out[j]=1
        if orig!=out[j]:log['preserved_front_shot']=[a,orig,out[j],round(cd,2)]
        return out,log
