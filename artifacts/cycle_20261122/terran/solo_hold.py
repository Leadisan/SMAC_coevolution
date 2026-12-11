"""Single surviving rifle: preserve a real ready shot, and move during reload toward supported firing range."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,attack,damage,endpoints
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.station=None
    def act(self,s,default):
        axes,phase=self.base.act(s,default)
        live={a:u for a,u in s['allies'].items() if u['alive']};g={a:u for a,u in live.items() if u['unit_type_id']!=54}
        f={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        if len(g)!=1 or not f:return axes,phase
        a,u=next(iter(g.items()));p=u['position'];i=idx(a);rel=s['relations'][a]
        legal=[e for e in f if rel[e]['smac_attack_available']];reachable=[e for e in f if rel[e]['in_weapon_range']]
        priority=lambda e:f[e]['health']/damage(u,f[e])+.15*rel[e]['distance']
        target=min(legal or reachable or list(f),key=priority)
        if u['weapon_cooldown_loops']<=8 and reachable:
            axes[i]=attack(min(legal,key=priority)) if legal else 1
        else:
            med=[v for v in live.values() if v['unit_type_id']==54]
            er={e:(5 if v['unit_type_id']==48 else 6)+u['radius']+v['radius'] for e,v in f.items()}
            own=(5 if u['unit_type_id']==48 else 6)+u['radius']+f[target]['radius']
            def evaluate(q):
                gap=dist(q,f[target]['position'])-own
                possible=sum(damage(v,u) for e,v in f.items() if dist(v['position'],q)<er[e]+.1)
                beam=min((max(0,dist(q,v['position'])-3.8) for v in med),default=0)
                return -.14*possible-1.25*max(0,gap)-.5*beam+.18*min(gap,0)
            opts=[(1,p),*endpoints(s,a)];axes[i]=max(opts,key=lambda z:(evaluate(z[1]),z[0]==axes[i]))[0]
        return axes,'solo_sustainable'
