"""Solo shooter: use own previous HP loss to estimate the next enemy firing window and recover between salvos."""
from gate import TeamPolicy as Base
from policy1 import attack,damage,idx,dist,endpoints
class TeamPolicy:
    def __init__(self):
        self.original=Base()
        self.prior={}
        self.last_hit={}
        self.time=0
        self.variant='clock'
    def act(self,s,base):
        o,phase=self.original.act(s,base);self.time+=8
        g={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if len(g)!=1 or len(f)!=1: return o,phase
        a,u=next(iter(g.items()));e,v=next(iter(f.items()));key=(a,e);i=idx(a)
        own_cd=u['weapon_cooldown_loops'];ap=u['position'];ep=v['position'];r=s['relations'][a][e]
        if u['health_lost_since_previous_decision']>0:self.last_hit[key]=self.time-4
        elapsed=self.time-self.last_hit.get(key,-1000)
        period=24 if v['unit_type_id']==51 else 14
        ready_in=0 if elapsed>period else period-elapsed
        own_range=(5 if u['unit_type_id']==48 else 6)+u['radius']+v['radius']
        enemy_range=(5 if v['unit_type_id']==48 else 6)+u['radius']+v['radius']
        if r['in_weapon_range'] and own_cd<=8:
            o[i]=attack(e) if r['smac_attack_available'] else 1
            return o,'duel_ready'
        med=[z for z in s['allies'].values() if z['alive'] and z['unit_type_id']==54]
        healable=self.variant=='heal' and med and u['health']<u['max_health']*.72 and u['health']<v['health']+.75*damage(v,u)
        opts=[(1,ap),*endpoints(s,a)]
        if (own_cd>=10 or healable) and ready_in<=10 and dist(ap,ep)<enemy_range+1.3:
            def score(q):
                avoid=min(enemy_range+1.8,dist(q,ep))
                regain=max(0,dist(q,ep)-own_range-1.3)
                heal=min((max(0,dist(q,z['position'])-3.5) for z in med),default=0)
                return avoid-.45*regain-(.8*heal if healable else 0)
            best=max(opts,key=lambda x:(score(x[1]),x[0]==o[i]))
            if score(best[1])>score(ap)+.12:o[i]=best[0];return o,'duel_break'
        if not r['in_weapon_range']:
            near=min(opts,key=lambda row:dist(row[1],ep))
            if dist(near[1],ep)<dist(ap,ep)-.12:o[i]=near[0]
        return o,'duel_recover'
