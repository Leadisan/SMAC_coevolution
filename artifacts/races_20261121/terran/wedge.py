"""Concentrated spawn: all rifles approach one contact, with finite advance during reload."""
from intercept import TeamPolicy as Outside
from policy1 import idx,dist,endpoints,damage,attack

class TeamPolicy:
    def __init__(self):
        self.old=Outside()
        self.mode='wedge'
        self.contact=None
        self.spread=None

    def act(self,s,base):
        out,phase=self.old.act(s,base)
        all_live={a:u for a,u in s['allies'].items() if u['alive']}
        g={a:u for a,u in all_live.items() if u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if self.spread is None:
            ps=[x['position'] for x in all_live.values()]
            self.spread=max(dist(a,b) for a in ps for b in ps)>6
        if self.spread or not f or not g:return out,phase
        rates={a:(.58 if u['unit_type_id']==48 else .32) for a,u in g.items()}
        def value(e):
            foe=f[e]
            gap={a:max(0,s['relations'][a][e]['distance']-(5 if u['unit_type_id']==48 else 6)-u['radius']-foe['radius']) for a,u in g.items()}
            damage_all=sum(damage(u,foe)*rates[a]/(1+.3*gap[a]) for a,u in g.items())
            return foe['health']/max(1,damage_all)+.6*max(gap.values())+.35*sum(gap.values())/len(g)+1.7*(e!=self.contact)
        self.contact=min(f,key=value);foe=f[self.contact];fp=foe['position']
        for a,u in g.items():
            rel=s['relations'][a];pos=u['position'];cd=u['weapon_cooldown_loops'];i=idx(a)
            if rel[self.contact]['smac_attack_available']:
                out[i]=attack(self.contact)
                continue
            if rel[self.contact]['in_weapon_range'] and cd<=5:
                out[i]=1
                continue
            legal=[e for e in f if rel[e]['smac_attack_available']]
            if legal and cd<=4:
                out[i]=attack(min(legal,key=value));continue
            if out[i] in (2,3,4,5) and cd>8 and u['health_lost_since_previous_decision']>0 and self.mode=='protect':
                continue
            choices=[(1,pos),*endpoints(s,a)]
            def rank(q):
                approach=min(8,dist(pos,fp))-min(8,dist(q,fp)) if dist(pos,fp)<8 else dist(pos,fp)-dist(q,fp)
                crowd=sum(max(0,1.1-dist(q,v['position'])) for b,v in g.items() if b!=a)
                return approach-.65*crowd
            out[i]=max(choices,key=lambda c:(rank(c[1]),c[0]==out[i]))[0]
        return out,'concentrated_'+self.mode
