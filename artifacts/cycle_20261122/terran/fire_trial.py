"""A ready rifle with a viable affordable shot can attack before a long rally or retreat."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.variant='hold'
    def act(self,s,default):
        act,mode=self.base.act(s,default)
        g={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        for a,u in g.items():
            i=idx(a)
            if not f or act[i] not in (2,3,4,5) or u['weapon_cooldown_loops']>4:continue
            legal=[e for e in f if s['relations'][a][e]['smac_attack_available']]
            reach=[e for e in f if s['relations'][a][e]['in_weapon_range']]
            if not reach:continue
            incoming=sum(damage(v,u) for e,v in f.items() if s['relations'][a][e]['in_enemy_weapon_range'])
            e=min(reach,key=lambda e:f[e]['health']/damage(u,f[e]))
            if u['health']<incoming*1.4 and f[e]['health']>damage(u,f[e]):continue
            if legal:
                target=min(legal,key=lambda e:f[e]['health']/damage(u,f[e]))
                act[i]=attack(target)
            else:act[i]=1
            mode='affordable_first_shot'
        return act,mode
