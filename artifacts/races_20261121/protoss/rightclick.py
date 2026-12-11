"""Stalker-dense opening policies for native weapon acquisition at actual firing range."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.variant=variant;self.scope=None;self.age=0;self.e=None
    def act(self,payload,base_actions):
        s=payload['state'];live=public(s);foes=s['visible_enemies'];base=self.base.act(payload,base_actions);orders=base.copy()
        self.telemetry={'events':{}};self.age+=1
        if self.scope is None:self.scope=sum(u['unit_type_id']==74 for u in live.values())>=4 and not any(u['unit_type_id']==4 for u in live.values())
        if not self.scope:return orders
        scattered=self.base.telemetry['controller']=='muster_contact'
        if scattered and self.base.original.controller.muster.phase!='combat':return orders
        if not foes:
            if not scattered and self.age<=10 and self.variant!='st_conserve':
                for a in live:orders[idx(a)]=1
            return orders
        shoot={a:[e for e in foes if tools.legal_shot(s,a,e)] for a in live}
        if self.e not in foes or not any(self.e in es for es in shoot.values()):
            self.e=max(foes,key=lambda e:sum(e in es for es in shoot.values())+.01*(160-min(160,hp(foes[e]))))
        for a,u in live.items():
            i=idx(a);pos=u['position']
            if u['unit_type_id']!=74:continue
            close=[e for e in foes if s['relations'][a][e]['in_weapon_range']]
            if self.variant=='st_swarm':
                if self.e in shoot[a]:orders[i]=6+idx(self.e)
                elif shoot[a]:orders[i]=6+idx(min(shoot[a],key=lambda e:hp(foes[e])))
                elif close and u['weapon_cooldown_loops']<=8:orders[i]=1
                else:orders[i]=tools.move_toward(s,a,foes[self.e]['position'],orders[i])[0]
            elif close:
                if self.variant=='st_conserve' and any(hp(foes[e])<=36 for e in shoot[a]):continue
                if self.variant=='st_antiblob' and u['weapon_cooldown_loops']>8:
                    n=sum(dist(pos,v['position'])<2 for b,v in live.items() if b!=a)
                    if n>=2:
                        opts=[(sum(min(3.,dist(q,v['position'])) for b,v in live.items() if b!=a),j) for j,q in tools.destinations(s,a) if any(dist(q,foes[e]['position'])<=reach(u,foes[e]) for e in close)]
                        if opts:orders[i]=max(opts)[1];continue
                orders[i]=1
            if orders[i]!=base[i]:self.telemetry['events'][a]=[base[i],orders[i]]
        return orders
