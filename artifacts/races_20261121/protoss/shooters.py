"""Stalker firing lanes on cooldown, keeping the next volley and spacing allies."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy()
    def act(self,payload,base_actions):
        s=payload['state'];orig=self.base.act(payload,base_actions);orders=orig.copy()
        self.telemetry={'events':{},'variant':self.variant}
        live=public(s);foes=s['visible_enemies']
        if not foes:return orders
        if self.base.telemetry['controller']=='muster_contact' and self.base.original.controller.muster.phase!='combat':return orders
        reserved={a:u['position'] for a,u in live.items()}
        for a,u in live.items():
            if u['unit_type_id']!=74:continue
            raw=tools.attack_target(orig,a);src=u['position'];cd=u['weapon_cooldown_loops']
            if cd<=8:continue
            e=raw if raw in foes else min(foes,key=lambda k:dist(foes[k]['position'],src))
            v=foes[e];reach_limit=s['relations'][a][e]['smac_attack_distance_limit'];on=src
            goal=4.4 if self.variant=='close' else 5.5
            if self.variant=='melee_clear':
                if not any(k['unit_type_id']==73 for k in foes.values()):continue
                goal=5.9
            def cost(pos):
                shot=max(0.,dist(pos,v['position'])-goal)
                contact=sum(max(0.,3.8-dist(pos,foe['position']))**1.3 for foe in foes.values() if foe['unit_type_id']==73)
                crowd=sum(max(0.,2.-dist(pos,point)) for b,point in reserved.items() if b!=a)
                return 2*shot+1.1*contact+.4*crowd
            opts=[(cost(pos),act,pos) for act,pos in tools.destinations(s,a)]
            if opts:
                cr,act,pt=min(opts)
                if cost(src)>cr+.25 and (dist(pt,v['position'])<=reach_limit or dist(pt,v['position'])<dist(src,v['position'])):
                    reserved[a]=pt;orders[idx(a)]=act
            if orders[idx(a)]!=orig[idx(a)]:self.telemetry['events'][a]=[orig[idx(a)],orders[idx(a)],e]
        return orders
