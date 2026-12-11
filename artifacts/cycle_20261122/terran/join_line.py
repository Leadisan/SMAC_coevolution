"""A fresh Marauder joins a real teammate firing opportunity without cancelling its own ready return shot."""
from battery_focus import TeamPolicy as Current
from policy1 import idx,dist,endpoints,attack,damage
class TeamPolicy:
    def __init__(self):
        self.base=Current();self.last={};self.target={}
    def act(self,s,d):
        actions,phase=self.base.act(s,d)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        f={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        if not f or not any(v['unit_type_id']==54 for v in own.values()):return actions,phase
        evidence={}
        for b,v in own.items():
            if v['unit_type_id']==54:continue
            prev=self.last.get(b)
            if prev and prev[0]>=6 and v['weapon_cooldown_loops']>max(0,prev[1]-8)+.5:
                self.target[b]=['e'+str(prev[0]-6),3]
            elif b in self.target:self.target[b][1]-=1
            if b in self.target and self.target[b][1]>0 and self.target[b][0] in f:evidence[b]=self.target[b][0]
            cmd=actions[idx(b)]
            if cmd>=6 and v['weapon_cooldown_loops']<=6 and 'e'+str(cmd-6) in f:evidence[b]='e'+str(cmd-6)
        for a,u in own.items():
            if u['unit_type_id']!=51 or u['health']<u['max_health']*.75:continue
            i=idx(a);rr=s['relations'][a];direct=[e for e in f if rr[e]['smac_attack_available']];reached=[e for e in f if rr[e]['in_weapon_range']]
            if u['weapon_cooldown_loops']<=8 and reached:continue
            if u['health_lost_since_previous_decision']>0:continue
            allies=[e for b,e in evidence.items() if b!=a and rr[e]['distance']<10.7]
            if not allies:continue
            target=min(allies,key=lambda e:f[e]['health']/max(1,allies.count(e)))
            if target in direct:continue
            p=u['position'];goal=f[target]['position']
            def cost(q):
                proximity=dist(q,goal)
                crowd=sum(max(0,1.05-dist(q,v['position'])) for b,v in own.items() if b!=a and v['unit_type_id']!=54)
                threats=sum(damage(v,u) for v in f.values() if dist(q,v['position'])<(5 if v['unit_type_id']==48 else 6)+u['radius']+v['radius'])
                return proximity+.65*crowd+.07*threats
            opts=[(1,p),*endpoints(s,a)];best=min(opts,key=lambda t:cost(t[1]))
            if cost(best[1])<cost(p)-.16:actions[i]=best[0];phase='join_actual_fire_'+a+'_'+target
        self.last={b:(actions[idx(b)],v['weapon_cooldown_loops']) for b,v in own.items() if v['unit_type_id']!=54}
        return actions,phase
