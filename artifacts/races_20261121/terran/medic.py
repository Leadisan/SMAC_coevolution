"""Bind each Medivac to a reachable ground teammate; avoid double-assigning a new beam."""
from protect import TeamPolicy as Prior
from policy1 import dist,idx,towards
class TeamPolicy:
    def __init__(self):
        self.original=Prior();self.assignment={};self.variant='medic'
    def act(self,s,base):
        acts,mode=self.original.act(s,base)
        live={a:u for a,u in s['allies'].items() if u['alive']};g={a:u for a,u in live.items() if u['unit_type_id']!=54};m={a:u for a,u in live.items() if u['unit_type_id']==54}
        if not m or not g:return acts,mode
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        assigned={a:0 for a in g}
        heal={a:{v['target']:int(k) for k,v in s['heal_candidates'][a].items()} for a in m}
        for a in sorted(m,key=lambda x:(len(heal[x]),x)):
            origin=m[a]['position']
            def value(b):
                u=g[b];pos=u['position'];risk=sum(max(0,1-(dist(pos,v['position'])-5)/5) for v in f.values())
                missing=u['max_health']-u['health']
                need=min(5,missing/4)+1.15*min(2.4,risk)+.6*min(3,u['health_lost_since_previous_decision']/6)
                route=max(0,dist(origin,pos)-2)
                return need-.31*route-4.5*assigned[b]+.78*(b==self.assignment.get(a))+.55*(u['unit_type_id']==51)
            choices=list(heal[a]) or list(g)
            b=max(choices,key=value); self.assignment[a]=b;assigned[b]+=1
            if b in heal[a]:acts[idx(a)]=heal[a][b];continue
            p=g[b]['position'];target=p
            if f and self.variant=='behind':
                closest=min(f.values(),key=lambda v:dist(p,v['position']))['position'];l=dist(p,closest)
                if l>.1:target=[q+(q-z)*1.35/l for q,z in zip(p,closest)]
            acts[idx(a)]=towards(s,a,target) if dist(origin,target)>1.6 else 1
        return acts,'support_'+self.variant
