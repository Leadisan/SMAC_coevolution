"""Compact-team wing contact, or remove shooters threatening a future ranged duel."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.variant=variant;self.age=0;self.point=None;self.elected=None;self.released=False
    def act(self,payload,base_actions):
        s=payload['state'];live=public(s);foes=s['visible_enemies']
        base=self.base.act(payload,base_actions);self.telemetry={'variant':self.variant,'events':[]}
        orders=base.copy();self.age+=1
        if self.variant in ('rushwing','corner','winglate'):
            if not self.released and self.base.telemetry['controller']=='kite':
                self.opening(s,live,foes,orders)
        else:self.target_ranged(s,live,foes,orders)
        return orders
    def opening(self,s,live,foes,orders):
        if not live:return
        if self.point is None:
            pos=[v['position'] for v in live.values()]
            center=tuple(sum(x[i] for x in pos)/len(pos) for i in (0,1))
            corners=[(6,6),(6,26),(26,6),(26,26)] if self.variant!='winglate' else [(3,16),(16,3),(29,16),(16,29)]
            self.point=min(corners,key=lambda p:sum(dist(p,q) for q in pos))
            self.start=center
        any_contact=any(tools.legal_shot(s,a,e) for a in live for e in foes)
        together=any(sum(tools.legal_shot(s,a,e) for a in live)>=2 for e in foes)
        if self.age>15 or len(live)<5:
            self.released=True;return
        if self.variant=='rushwing':
            if together or self.age>7:self.released=True;return
            if foes:
                if self.elected not in foes:
                    self.elected=min(foes,key=lambda e:dist(foes[e]['position'],self.point))
                point=foes[self.elected]['position']
            else:point=self.point
        else:
            if any(dist(u['position'],self.point)<2 for u in live.values()) or (together and self.age>4):
                self.released=True;return
            point=self.point
        for a,u in live.items():
            hit=[e for e in foes if tools.legal_shot(s,a,e)]
            if hit and u['weapon_cooldown_loops']<=8:
                old=tools.attack_target(orders,a)
                action=6+idx(old if old in hit else min(hit,key=lambda e:hp(foes[e])))
            else:action,_=tools.move_toward(s,a,point,1)
            if action!=orders[idx(a)]:self.telemetry['events'].append((a,orders[idx(a)],action))
            orders[idx(a)]=action
    def target_ranged(self,s,live,foes,orders):
        if not live or not foes:return
        if self.base.telemetry['controller']=='muster_contact':
            ranged=sum(any(tools.legal_shot(s,a,e) for e in foes) for a in live)
            if self.age<=12 and ranged<2:return
        ranged=[e for e,u in foes.items() if u['unit_type_id'] in (74,4)]
        if not ranged:return
        def score(e):
            k=sum(1/(1+max(0,dist(u['position'],foes[e]['position'])-reach(u,foes[e]))) for u in live.values())
            val=(2.0 if foes[e]['unit_type_id']==4 else 1.)*k/(40.+hp(foes[e]))
            return val
        target=max(ranged,key=score)
        for a,u in live.items():
            old=tools.attack_target(orders,a);v=foes[target]
            if old==target:continue
            if self.variant=='hunter' and u['unit_type_id']==4:continue
            if old in foes and tools.legal_shot(s,a,old) and hp(foes[old])<=tools.combat.attack_budget(s,a,old):continue
            if self.variant!='dive' and orders[idx(a)] in (2,3,4,5) and u['weapon_cooldown_loops']>8:continue
            avail=[e for e in ranged if s['relations'][a][e]['smac_attack_available']]
            if avail:action=6+idx(max(avail,key=score))
            elif self.variant=='dive' and u['unit_type_id']==73:
                action,_=tools.move_toward(s,a,v['position'],orders[idx(a)])
            else:continue
            if action!=orders[idx(a)]:self.telemetry['events'].append((a,orders[idx(a)],action))
            orders[idx(a)]=action
