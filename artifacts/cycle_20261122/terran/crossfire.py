"""Concentrate multiple reachable rifles on one healable enemy despite the command/weapon-range gap."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack,endpoints
class TeamPolicy:
    def __init__(self):
        self.control=Champion();self.previous={};self.target=None;self.kind='pressure'
    def act(self,s,defaults):
        commands,phase=self.control.act(s,defaults)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        g={a:u for a,u in own.items() if u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if not f or not g or len(g)==len(own):return commands,phase
        def range_gap(a,e):
            u=g[a];return max(0,s['relations'][a][e]['distance']-(5 if u['unit_type_id']==48 else 6))
        def dps(a,e):
            gap=range_gap(a,e)
            return damage(g[a],f[e])/(1.65 if g[a]['unit_type_id']==48 else 3.05)/(1+.7*gap)
        def rank(e):
            v=f[e];coverage=sum(range_gap(a,e)<2.4 for a in g)
            before=self.previous.get(e,v['health']);injury=max(0,before-v['health'])
            return v['health']/max(1,sum(dps(a,e) for a in g))-.07*injury-1.6*(e==self.target)-.8*coverage
        target=min(f,key=rank);self.target=target
        self.previous={e:u['health'] for e,u in f.items()}
        if len(g)<2:return commands,phase
        nearby=[a for a in g if range_gap(a,target)<2.8]
        if len(nearby)<2:return commands,phase
        v=f[target]
        for a in nearby:
            u=g[a];i=idx(a);r=s['relations'][a][target];cd=u['weapon_cooldown_loops']
            wounded=u['health_lost_since_previous_decision']>0 and u['health']/u['max_health']<.84
            if wounded and commands[i] in (2,3,4,5):continue
            if r['smac_attack_available']:
                commands[i]=attack(target);phase='shared_fire';continue
            if any(s['relations'][a][e]['smac_attack_available'] and f[e]['health']<=damage(u,f[e]) for e in f) and cd<=6:continue
            if self.kind=='pressure' and cd<=5 and r['in_weapon_range'] and sum(s['relations'][a][e]['in_weapon_range'] for e in f)==1:continue
            p=u['position'];options=[(1,p),*endpoints(s,a)]
            def cost(q):
                gap=dist(q,v['position'])
                crowd=sum(max(0,1.15-dist(q,b['position'])) for k,b in g.items() if k!=a)
                return gap+.65*crowd
            step,point=min(options,key=lambda pp:cost(pp[1]))
            if cost(point)<cost(p)-.16:commands[i]=step;phase='enter_common_range'
        return commands,phase
