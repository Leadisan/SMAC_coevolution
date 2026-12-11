"""Pre-contact role assignment in a compact mixed rifle group, ending on the first observed shot."""
from champ import TeamPolicy as Previous
from policy1 import idx,dist,endpoints
from itertools import product
class TeamPolicy:
    def __init__(self):
        self.control=Previous();self.age=0;self.done=False;self.grouped=None
    def act(self,s,base):
        actions,phase=self.control.act(s,base);self.age+=1
        own={a:u for a,u in s['allies'].items() if u['alive']}
        guns={a:u for a,u in own.items() if u['unit_type_id']!=54}
        if self.grouped is None:
            p=[x['position'] for x in own.values()];self.grouped=max(dist(a,b) for a in p for b in p)<=6
        us={a:u for a,u in guns.items() if u['unit_type_id']==48}
        guards={a:u for a,u in guns.items() if u['unit_type_id']==51}
        foes={e:x for e,x in s['visible_enemies'].items() if x['unit_type_id']!=54}
        if (any(u['weapon_cooldown_loops']>0 or u['health_lost_since_previous_decision']>0 for u in guns.values()) or self.age>13):self.done=True
        if self.done or not self.grouped or not guards or not us or not foes:return actions,phase
        for e,v in sorted(foes.items(),key=lambda en:min(dist(g['position'],en[1]['position']) for g in us.values())):
            p=v['position'];m=min(us,key=lambda a:dist(us[a]['position'],p));h=min(guards,key=lambda a:dist(guards[a]['position'],p))
            u=us[m];tank=guards[h];mu,hu=u['position'],tank['position'];mg,hg=dist(mu,p),dist(hu,p)
            if hg+.4<mg or mg>9.7 or hg>mg+1.8:continue
            if s['relations'][m][e]['in_weapon_range'] or s['relations'][h][e]['in_weapon_range']:continue
            def utility(q,r):
                guard_gap=dist(r,p);marine_gap=dist(q,p)
                same_lane=dist(r,q)<.75
                return min(1.2,marine_gap-guard_gap)*1.6 - .28*max(0,marine_gap-mg)-.17*guard_gap-1.1*same_lane
            m_opts=[(1,mu),*endpoints(s,m)];h_opts=[(1,hu),*endpoints(s,h)]
            m_choice,h_choice=max(product(m_opts,h_opts),key=lambda x:utility(x[0][1],x[1][1]))
            if utility(m_choice[1],h_choice[1])>utility(mu,hu)+.4:
                actions[idx(m)]=m_choice[0];actions[idx(h)]=h_choice[0]
                return actions,'precontact_roles_'+m+'_'+h
        return actions,phase
