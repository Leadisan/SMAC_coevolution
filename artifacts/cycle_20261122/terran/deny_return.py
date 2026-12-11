"""When a Marauder-heavy ground roster already has a shot, assign the target by enemy attacks prevented per friendly volley."""
from join_line import TeamPolicy as Current
from policy1 import idx, attack, damage
from math import ceil


class TeamPolicy:
    def __init__(self):
        self.base = Current()
        self.eligible = None
        self.previous = None

    def act(self, s, d):
        orders, mode = self.base.act(s, d)
        own = {a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id'] != 54}
        if self.eligible is None:
            self.eligible = len(own)==5 and sum(u['unit_type_id']==51 for u in own.values())>=3
        if not self.eligible or len(own)<2:return orders, mode
        foe = {e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        if len(foe)<2:return orders, mode
        ready = {a:u for a,u in own.items() if orders[idx(a)]>=6 and u['weapon_cooldown_loops']<=8}
        if not ready:return orders,mode
        def valuation(e,v):
            assigned=[u for a,u in ready.items() if s['relations'][a][e]['smac_attack_available']]
            if not assigned:return 0
            incoming=[damage(v,u) for a,u in own.items() if s['relations'][a][e]['in_enemy_weapon_range']]
            if not incoming:return 0
            volley=sum(damage(u,v) for u in assigned)
            shots=max(1,v['health']/volley)
            period=(14 if v['unit_type_id']==48 else 25)
            threat=sum(sorted(incoming,reverse=True)[:2])/min(2,len(incoming))
            return (threat/period)/shots*(1.10 if self.previous==e else 1)
        quality={e:valuation(e,v) for e,v in foe.items()}
        target=max(foe,key=quality.get)
        if quality[target]<=0:return orders,mode
        for a,u in ready.items():
            i=idx(a);prior='e'+str(orders[i]-6)
            if target==prior or prior not in foe or not s['relations'][a][target]['smac_attack_available']:continue
            if foe[prior]['health']<=damage(u,foe[prior]):continue
            if quality[target]>1.20*quality.get(prior,0):
                orders[i]=attack(target);mode='deny_armed_return_'+a+'_'+target
        self.previous=target
        return orders,mode
