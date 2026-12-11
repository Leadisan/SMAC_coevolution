"""A rifle leaves range during its own reload only if a damage window can be removed while retaining its next shot."""
from support_shot import TeamPolicy as Current
from policy1 import idx,dist,damage,endpoints
class TeamPolicy:
    def __init__(self):
        self.base=Current();self.previous={};self.variant='strict'
    def act(self,s,default):
        old,phase=self.base.act(s,default)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        guns={a:u for a,u in own.items() if u['unit_type_id']!=54}
        f={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        previous=self.previous;self.previous={e:v['position'] for e,v in f.items()}
        for a,u in guns.items():
            i=idx(a);cd=u['weapon_cooldown_loops'];p=u['position']
            if not f or cd<10 or old[i] in (2,3,4,5):continue
            available=[e for e in f if s['relations'][a][e]['in_weapon_range']]
            if not available:continue
            specified='e'+str(old[i]-6)
            target=specified if specified in available else min(available,key=lambda e:f[e]['health']/damage(u,f[e]))
            own_r=(5 if u['unit_type_id']==48 else 6)+u['radius']+f[target]['radius']
            closing={}
            for e,v in f.items():
                pos=v['position'];prev=previous.get(e,pos);dx,dy=pos[0]-prev[0],pos[1]-prev[1]
                closing[e]=[max(0,min(32,pos[0]+dx*.8)),max(0,min(32,pos[1]+dy*.8))]
            med=[v for b,v in own.items() if v['unit_type_id']==54 and old[idx(b)]==6+i]
            def evaluation(q):
                hits=0.;pressure=0.
                for e,v in f.items():
                    radius=(5 if v['unit_type_id']==48 else 6)+u['radius']+v['radius']
                    gap=dist(q,closing[e])-radius
                    if gap<=.12:hits+=damage(v,u)
                    pressure+=max(0,1.3-gap)/2
                period=damage(u,f[target]);shot_gap=dist(q,closing[target])-own_r
                # A single return step after this one is available only for a long reload.
                allowance=.8 if cd>=17 else .08
                bad=max(0,shot_gap-allowance)
                heal_gap=min((max(0,dist(q,v['position'])-4.2) for v in med),default=0)
                return -hits-.5*pressure-2.2*period*bad-8*heal_gap
            score=evaluation(p)
            opts=[(k,q) for k,q in endpoints(s,a) if dist(q,closing[target])<=own_r+(.8 if cd>=17 else .08)]
            if not opts:continue
            step,q=max(opts,key=lambda row:evaluation(row[1]))
            gain=evaluation(q)-score
            if gain>(3 if self.variant=='strict' else .6):
                old[i]=step;phase='reload_retain_'+a
        return old,phase
