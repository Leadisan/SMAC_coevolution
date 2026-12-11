"""One lateral step after two observed stalled legal walking commands."""
from layout import TeamPolicy as Nominal
from policy1 import dist,idx,endpoints
class TeamPolicy:
    def __init__(self):
        self.base=Nominal();self.previous={};self.streak={};self.used=set()
    def act(self,s,base):
        acts,_=self.base.act(s,base);mode='original';live={a:u for a,u in s['allies'].items() if u['alive']}
        for a,u in live.items():
            if u['unit_type_id']==54:continue
            p=u['position'];i=idx(a);o=self.previous.get(a)
            stalled=o is not None and 2<=o[1]<=5 and dist(o[0],p)<.22
            shots=any(q['smac_attack_available'] for q in s['relations'][a].values())
            self.streak[a]=self.streak.get(a,0)+1 if stalled and not shots else 0
            if self.streak[a]>=2 and a not in self.used and 2<=acts[i]<=5 and s['visible_enemies']:
                allowed=(4,5) if acts[i] in (2,3) else (2,3)
                others=[v['position'] for b,v in live.items() if b!=a and v['unit_type_id']!=54];foes=[v['position'] for v in s['visible_enemies'].values() if v['unit_type_id']!=54]
                if others and foes and min(dist(p,q) for q in others)<2.5:
                    ranks=[(min(dist(q,h) for h in others)-.4*min(dist(q,z) for z in foes),k) for k,q in endpoints(s,a) if k in allowed]
                    if ranks:acts[i]=max(ranks)[1];self.used.add(a);mode='detour_'+a
            self.previous[a]=p,acts[i]
        return acts,mode
