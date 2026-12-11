"""Before the first shared salvo, withdraw an isolated front shooter through the team's range."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.variant=variant;self.scope=None;self.age=0;self.used=0;self.front=None;self.target=None
    def act(self,payload,base_actions):
        s=payload['state'];orders=self.base.act(payload,base_actions);self.age+=1;self.telemetry={'events':{}}
        live=public(s);foes=s['visible_enemies']
        if self.scope is None:self.scope=all(u['unit_type_id']!=4 for u in live.values()) and sum(u['unit_type_id']==74 for u in live.values())>=3
        if not self.scope or self.age>32 or self.used>=6 or len(live)<4 or not foes:return orders
        candidates=[];geo={a:{e for e,v in foes.items() if dist(u['position'],v['position'])<=reach(v,u)+1.2} for a,u in live.items()}
        for a,u in live.items():
            es=geo[a];pos=u['position']
            if len(es)<(2 if self.variant=='crossback' else 3):continue
            nearest=sum(a==min(live,key=lambda j:dist(live[j]['position'],foes[e]['position'])) for e in es)
            if nearest<2 and self.front!=a:continue
            for e in es:
                cover=sum(tools.legal_shot(s,b,e) for b in live if b!=a)
                if cover>=(3 if self.variant=='salvo_hold' else 2):continue
                gap=sum(dist(v['position'],foes[e]['position']) for b,v in live.items() if b!=a)/(len(live)-1)-dist(pos,foes[e]['position'])
                if gap<.75:continue
                candidates.append((nearest, len(es), gap+.15*(a==self.front),-cover,a,e))
        if not candidates:return orders
        *_,a,e=max(candidates);pos=live[a]['position']
        if self.variant=='salvo_hold' and live[a]['weapon_cooldown_loops']<=8 and any(tools.legal_shot(s,a,k) for k in foes) and hp(live[a])>100:return orders
        center=[sum(u['position'][k] for b,u in live.items() if b!=a)/(len(live)-1) for k in (0,1)]
        def risk(p):
            near=sum(max(0.,2.+reach(foes[x],live[a])-dist(p,foes[x]['position'])) for x in geo[a])
            return near+.4*dist(p,center)
        choices=[(risk(p),m,p) for m,p in tools.destinations(s,a)]
        if not choices:return orders
        cost,m,p=min(choices)
        if cost>=risk(pos)-.3:return orders
        self.front,self.target=a,e;self.used+=1
        old=orders[idx(a)];orders[idx(a)]=m;self.telemetry['events'][a]=[old,m,'lead',e]
        if self.variant!='crossback':
            for b,u in live.items():
                if b==a or u['unit_type_id']!=74:continue
                if tools.legal_shot(s,b,e):
                    if u['weapon_cooldown_loops']<=8:orders[idx(b)]=6+idx(e)
                elif not any(tools.legal_shot(s,b,k) for k in foes):
                    f=foes[e]['position'];act,_=tools.move_toward(s,b,f,orders[idx(b)])
                    orders[idx(b)]=act
        return orders
