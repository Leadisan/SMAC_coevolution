"""On a ground-only first contact, test a bounded escape with two real supporting shooters."""
from join_line import TeamPolicy as Default
from policy1 import idx,dist,damage,endpoints

class TeamPolicy:
    def __init__(self):
        self.main=Default();self.ground=None;self.used=False;self.actor=None;self.remaining=0
    def act(self,s,d):
        out,mode=self.main.act(s,d)
        own={a:u for a,u in s['allies'].items() if u['alive']};foe={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        if self.ground is None:self.ground=all(u['unit_type_id']!=54 for u in own.values())
        if not self.ground or len(own)<3 or not foe or self.used and not self.remaining:return out,mode
        assigned={a:[] for a in own}
        for e,v in foe.items():
            a=min(own,key=lambda k:s['relations'][k][e]['distance']);u=own[a]
            reach=(5 if v['unit_type_id']==48 else 6)+v['radius']+u['radius']
            if s['relations'][a][e]['distance']<=reach+.45:assigned[a].append(e)
        if self.actor is None:
            candidates=[a for a in own if len(assigned[a])>=2]
            if not candidates:return out,mode
            a=max(candidates,key=lambda k:sum(damage(foe[e],own[k]) for e in assigned[k])/own[k]['health'])
        else:a=self.actor
        if a not in own or len(assigned[a])<(1 if self.used else 2):self.remaining=0;return out,mode
        u=own[a];marks=assigned[a];covers={b for b,v in own.items() if b!=a and any(s['relations'][b][e]['in_weapon_range'] for e in marks) and v['weapon_cooldown_loops']<=12}
        if len(covers)<(1 if self.used else 2):self.remaining=0;return out,mode
        if any(s['relations'][a][e]['smac_attack_available'] and foe[e]['health']<=damage(u,foe[e]) and u['weapon_cooldown_loops']<=6 for e in foe):self.remaining=0;return out,mode
        p=u['position'];ally_centroid=[sum(own[b]['position'][j] for b in covers)/len(covers) for j in range(2)]
        def gain(point):
            # Fixed three-decision directional horizon. SC2 may still keep pursuing, so reward space regained and continuing team overlap.
            end=[max(.8,min(31.2,p[j]+3*(point[j]-p[j]))) for j in range(2)]
            gaps=[dist(end,foe[e]['position'])-(5 if foe[e]['unit_type_id']==48 else 6)-foe[e]['radius']-u['radius'] for e in marks]
            crowd=sum(max(0,1.0-dist(point,own[b]['position'])) for b in own if a!=b)
            return min(gaps)+.35*sum(gaps)/len(gaps)-.22*max(0,dist(end,ally_centroid)-3)-.8*crowd
        opts=list(endpoints(s,a));
        if not opts:return out,mode
        move,pt=max(opts,key=lambda v:gain(v[1]));old=out[idx(a)]
        if gain(pt)<gain(p)+1.1:return out,mode
        incoming=sum(damage(foe[e],u) for e in marks)
        if not self.used and (incoming<.25*u['health'] and u['health_lost_since_previous_decision']==0):return out,mode
        if not self.used:self.used=True;self.actor=a;self.remaining=3
        self.remaining-=1;out[idx(a)]=move
        return out,'first_contact_cover_'+a
