"""Preserve an injured, unsupported rifle's existing escape when the only shot would rely on native auto-acquisition."""
from support_shot import TeamPolicy as Incumbent
from champ import TeamPolicy as Champion
from policy1 import idx,dist,endpoints,damage
class TeamPolicy:
    def __init__(self):
        self.inc=Incumbent();self.base=Champion();self.kind='native'
    def act(self,s,default):
        improved,mode=self.inc.act(s,default)
        old,_=self.base.act(s,default)
        if improved==old:return improved,mode
        living={a:u for a,u in s['allies'].items() if u['alive']};foe={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        guns={a:u for a,u in living.items() if u['unit_type_id']!=54};meds={a:u for a,u in living.items() if u['unit_type_id']==54}
        for a,u in guns.items():
            i=idx(a);oldcmd=old[i]
            if improved[i]==oldcmd or oldcmd not in (2,3,4,5) or u['health']>.70*u['max_health']:continue
            if self.kind=='native' and improved[i]!=1:continue
            rel=s['relations'][a];hit=[e for e in foe if rel[e]['in_weapon_range']]
            if not hit or any(foe[e]['health']<=damage(u,foe[e]) for e in hit):continue
            heal=any(improved[idx(b)]==6+i and any(v['target']==a for v in s['heal_candidates'].get(b,{}).values()) for b in meds)
            follow=any(s['relations'][b][e]['in_weapon_range'] and ally['weapon_cooldown_loops']<=8 for b,ally in guns.items() if b!=a for e in hit)
            if heal or follow:continue
            q=dict(endpoints(s,a)).get(oldcmd)
            if not q:continue
            breaks=False
            for e in hit:
                v=foe[e];lim=(5 if v['unit_type_id']==48 else 6)+u['radius']+v['radius']
                if rel[e]['in_enemy_weapon_range'] and dist(q,v['position'])>lim+.12:breaks=True
            if breaks:improved[i]=oldcmd;mode='preserve_escape_'+a
        return improved,mode
