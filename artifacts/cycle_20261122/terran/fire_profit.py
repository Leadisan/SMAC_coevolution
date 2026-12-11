"""Fire on the current decision when a public estimate justifies delaying the intended move by one beat."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack,endpoints
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.lastpos={};self.variant='8'
    def act(self,s,default):
        actions,mode=self.base.act(s,default)
        own={a:u for a,u in s['allies'].items() if u['alive']};guns={a:u for a,u in own.items() if u['unit_type_id']!=54};foes={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        if len(own)==len(guns) or not foes:return actions,mode
        for a,u in guns.items():
            step=actions[idx(a)];cd=u['weapon_cooldown_loops']
            if step not in (2,3,4,5) or cd>8:continue
            rc=s['relations'][a];poss=[e for e in foes if rc[e]['in_weapon_range']]
            if not poss:continue
            direct=[e for e in poss if rc[e]['smac_attack_available']];p=u['position'];m=dict(endpoints(s,a)).get(step)
            if m is None:continue
            def incoming(q):
                return sum(damage(v,u) for e,v in foes.items() if dist(q,v['position'])<=(5 if v['unit_type_id']==48 else 6)+v['radius']+u['radius'])
            before=incoming(p);after=incoming(m);exposed=max(0,before-after)
            def hp(e):return foes[e]['health']/damage(u,foes[e])
            e=min(direct or poss,key=hp);can_kill=hp(e)<=1
            recovery=0
            if self.variant=='trade':
                for b,z in own.items():
                    if z['unit_type_id']!=54:continue
                    can_heal=any(v['target']==a for v in s['heal_candidates'].get(b,{}).values())
                    if can_heal and actions[idx(b)]==6+idx(a):recovery=4.5;break
                # A route losing the enemy's range can save an actual packet.
                # An already aimed supporter can capture the subsequent shot.
                if exposed>recovery and u['health_lost_since_previous_decision']>0 and not can_kill:continue
                gain=sum(not rc[k]['in_weapon_range'] and dist(m,v['position'])<(5 if u['unit_type_id']==48 else 6)+u['radius']+v['radius'] for k,v in foes.items())
                if gain>=2 and not can_kill:continue
            if u['health']+recovery<1.4*before and not can_kill:continue
            actions[idx(a)]=attack(e) if direct else 1;mode='medical_ready_'+self.variant
        return actions,mode
