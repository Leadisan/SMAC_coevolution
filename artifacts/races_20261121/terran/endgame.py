"""One/two surviving ground units: acquire the first real shot and return after cooldown."""
from gate import TeamPolicy as Opening
from policy1 import idx,dist,towards,endpoints,attack,damage
class TeamPolicy:
    def __init__(self):
        self.base=Opening();self.variant='both';self.hurt={}
    def act(self,s,base):
        out,phase=self.base.act(s,base)
        g={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if len(g) not in (1,2) or not f or (self.variant=='solo' and len(g)!=1) or (self.variant=='pair' and len(g)!=2):return out,phase
        reachable={a:[e for e in f if s['relations'][a][e]['smac_attack_available']] for a in g}
        def turns(a,e):
            return max(0,s['relations'][a][e]['distance']-(5 if g[a]['unit_type_id']==48 else 6))/1.125
        target=min(f,key=lambda e:f[e]['health']/max(2,sum(damage(u,f[e])/(1+turns(a,e)*.45) for a,u in g.items())))
        for a,u in g.items():
            cd=u['weapon_cooldown_loops'];p=u['position']
            e=target if target in reachable[a] or not reachable[a] else min(reachable[a],key=lambda e:f[e]['health']/damage(u,f[e]))
            foe=f[e];relation=s['relations'][a][e];R=(5 if u['unit_type_id']==48 else 6)+u['radius']+foe['radius']
            if relation['smac_attack_available']:act=attack(e)
            elif relation['in_weapon_range']:act=1
            else:act=towards(s,a,foe['position'])
            if cd>8:
                risk=[e0 for e0 in f if s['relations'][a][e0]['in_enemy_weapon_range']]
                if risk:
                    def safety(point):
                        return min(dist(point,f[z]['position'])-(5 if f[z]['unit_type_id']==48 else 6)-f[z]['radius']-u['radius'] for z in risk)
                    # Recover actual firing at the next opportunity, even in the
                    # annulus between native weapon range and SMAC mask.
                    opts=[(safety(q),k) for k,q in endpoints(s,a) if dist(q,foe['position'])<=R+.04]
                    if opts and max(opts)[0]>safety(p)+.14:act=max(opts)[1]
            out[idx(a)]=act
        return out,'endgame_'+str(len(g))
