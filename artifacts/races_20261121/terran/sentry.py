"""Fire-on-contact defense; hold allows engine acquisition at native range between decisions."""
from policy1 import TeamPolicy as Base,center,dist,idx,attack,damage,towards,endpoints
class TeamPolicy(Base):
    def __init__(self):
        super().__init__();self.mode='dodge';self.variant='sentry';self.anchor=None
    def act(self,s,base):
        original,_=super().act(s,base)
        live={a:u for a,u in s['allies'].items() if u['alive']}
        gun={a:u for a,u in live.items() if u['unit_type_id']!=54}
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if not gun:return original,'no_fighter'
        orders=original.copy(); xy=center(list(gun.values()))
        hittable={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in gun}
        for a,u in gun.items():
            gap={e:s['relations'][a][e]['distance'] for e in foes}
            # Move in support of a separated nearest pair. Hold before a known
            # enemy enters native range to finish the attack wind-up mid step.
            if hittable[a]:
                def priority(e):
                    v=foes[e]
                    shooters=[b for b in gun if e in hittable[b]]
                    return v['health']/(sum(damage(gun[b],v) for b in shooters)*(.9 if v['unit_type_id']==51 else 1.1)),gap[e]
                orders[idx(a)]=attack(min(hittable[a],key=priority))
            elif self.variant=='plant':
                orders[idx(a)]=1
            elif not foes:
                orders[idx(a)]=towards(s,a,xy) if self.diameter>6 and dist(u['position'],xy)>2 else 1
            elif min(gap.values()) <=(8.8 if u['unit_type_id']==51 else 7.9):
                orders[idx(a)]=1
            else:
                e=min(foes,key=lambda e:(gap[e]-1.5*sum(e in hittable[b] for b in gun),e))
                # If opponents approach within one step of range, guard, else join.
                orders[idx(a)]=towards(s,a,foes[e]['position']) if self.variant=='sentry' else towards(s,a,xy)
            if self.variant=='reach' and u['weapon_cooldown_loops']>8 and hittable[a]:
                threats=[e for e in foes if s['relations'][a][e]['in_enemy_weapon_range']]
                if threats:
                    def score(p):
                        return min(dist(p,foes[e]['position']) for e in threats)-.14*dist(p,xy)
                    c=[(score(p),k) for k,p in endpoints(s,a) if any(dist(p,foes[e]['position'])<=(6.9 if u['unit_type_id']==51 else 5.7) for e in hittable[a])]
                    if c and max(c)[0]>score(u['position'])+.25:orders[idx(a)]=max(c)[1]
        return orders,self.variant
