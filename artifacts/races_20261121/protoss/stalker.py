"""A Stalker can wait for engine auto-acquisition across the SMAC order boundary."""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.prev_foes={}
    def act(self,payload,base_actions):
        s=payload['state'];orig=self.base.act(payload,base_actions);orders=orig.copy();self.telemetry={'events':{}}
        if self.variant in ('volley_bridge','bridge_edge'):self.bridge(s,orders)
        if self.variant!='volley_bridge':self.recharge(s,orders)
        self.prev_foes={e:tuple(v['position']) for e,v in s['visible_enemies'].items()}
        return orders
    def bridge(self,s,orders):
        if self.base.telemetry['controller']!='muster_contact' or self.base.original.controller.muster.phase=='combat':return
        foes=s['visible_enemies'];live=public(s)
        options=[]
        for e,v in foes.items():
            shooters=[a for a,u in live.items() if u['weapon_cooldown_loops']<=8 and tools.legal_shot(s,a,e)]
            if len(shooters)<2:continue
            volley=sum(tools.combat.attack_budget(s,a,e) for a in shooters)
            if 2*volley>=hp(v):
                options.append((hp(v)/volley,e,shooters))
        if not options:return
        _,e,shooters=min(options)
        for a in shooters:
            j=idx(a);act=6+idx(e)
            if orders[j]!=act:self.telemetry['events'][a]=['muster_volley',orders[j],act]
            orders[j]=act
    def recharge(self,s,orders):
        live=public(s);foes=s['visible_enemies']
        for a,u in live.items():
            if u['unit_type_id']!=74 or not foes:continue
            if self.variant=='duel_stalker' and len(live)>2:continue
            rel=s['relations'][a];src=u['position']
            contact=[e for e in foes if rel[e]['in_weapon_range']]
            direct=[e for e in contact if rel[e]['smac_attack_available']]
            cd=u['weapon_cooldown_loops']
            if cd<=8:
                if direct:continue
                if not contact:continue
                act=1
            else:
                if self.variant in ('native_edge','bridge_edge'):continue
                # Deny melee contact and stay on the natural weapon boundary.
                focus=min(foes,key=lambda e:rel[e]['distance'])
                target=foes[focus]
                if self.variant=='duel_stalker' and rel[focus]['distance']>8:continue
                if not contact:continue
                def value(pos):
                    sep=dist(pos,target['position']);legal=sep<=reach(u,target)-.10
                    if not legal:return -1000.
                    return sum(min(2.,dist(pos,v['position'])-reach(v,u))*(1.5 if v['unit_type_id']==73 else .7) for v in foes.values())+.07*sep
                opts=[(value(pos),act) for act,pos in tools.destinations(s,a)]
                if not opts or max(opts)[0]<=value(src)+.12:continue
                act=max(opts)[1]
            i=idx(a)
            if orders[i]!=act:self.telemetry['events'][a]=['stalker_stance',orders[i],act]
            orders[i]=act
