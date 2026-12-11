"""Estimate a pursuer from public history; allocate time to movement versus firing."""
import importlib.util
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
previous=module('curriculum_deployment',ROOT/'artifacts/curriculum_20261120/deployment/four_unit.py')
tools=module('protoss_public_tools',ROOT/'artifacts/vision_command_20261120/screen_command.py')
dist=math.dist
def hp(unit):return unit['effective_health']
def norm(v):return math.hypot(*v)
def unit_vec(a,b):
    v=b[0]-a[0],b[1]-a[1];m=max(.0001,norm(v));return v[0]/m,v[1]/m
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def idx(k):return int(k[1:])
REACH={4:7,73:.1,74:6}
def reach(a,b):return REACH[a['unit_type_id']]+a['radius']+b['radius']
def public(s):return {a:u for a,u in s['allies'].items() if u['alive']}
class Track:
    def __init__(self):
        self.initial=None;self.foes={};self.prev_allies={};self.follow={}
    def update(self,s):
        live=public(s);foes=s['visible_enemies']
        if self.initial is None:self.initial={a:u['position'] for a,u in live.items()}
        for e,v in foes.items():
            if not live:break
            q=v['position'];old=self.foes.get(e); candidates={}
            for a,u in live.items():
                pos=u['position'];nearest=dist(q,pos); prev=self.prev_allies.get(a,pos)
                score=-.10*nearest if old is not None else -dist(q,self.initial[a])
                if old is not None and dist(old,q)>.20:
                    score+=3.0*dot(unit_vec(old,q),unit_vec(old,prev))
                    if nearest<reach(v,u)+1.5:score+=.4
                if a==self.follow.get(e):score+=1.8
                candidates[a]=score
            self.follow[e]=max(candidates,key=candidates.get)
        self.foes={e:v['position'] for e,v in foes.items()}
        self.prev_allies={a:u['position'] for a,u in live.items()}
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.variant=variant;self.track=Track();self.age=0
        self.telemetry={};self.anchor=None;self.active={}
    def act(self,payload,base_actions):
        s=payload['state'];orders=self.base.act(payload,base_actions);self.age+=1
        live=public(s); foes=s['visible_enemies']; self.track.update(s)
        self.telemetry={'mode':self.variant,'overrides':{},'controller':self.base.telemetry['controller']}
        if not live:return orders
        final=orders.copy()
        if self.variant in ('spear','spear_kite') and self.age<=20:self.rendezvous(s,live,foes,final)
        if self.variant in ('drag','all_kite','spear_kite','cover_drag'):
            self.evade(s,live,foes,final)
        return final
    def rendezvous(self,s,live,foes,orders):
        # For a dispersed opening, choose the first reachable concentration of allied
        # fire, at one ally's location; adapt the anchor once there is actual contact.
        if self.anchor is False or self.base.telemetry['controller']!='muster_contact' or len(live)<4:return
        if self.anchor is None:
            def cost(u):
                ds=sorted(dist(u['position'],v['position']) for v in live.values())
                return ds[2]+.60*ds[3]+.2*ds[4]-.45*(u['unit_type_id']==4)-.10*dist(u['position'],(16,16))
            self.anchor=min(live.values(),key=cost)['position']
        ranged=[u['position'] for u in live.values() if u['unit_type_id']!=73]
        together=sum(dist(u['position'],self.anchor)<5.5 for u in live.values())
        if together>=4 and self.age>3:self.anchor=False
        if self.anchor is False:return
        for a,u in live.items():
            e=[e for e in foes if tools.legal_shot(s,a,e)]
            if e and u['weapon_cooldown_loops']<=8:
                old=tools.attack_target(orders,a)
                target=old if old in e else min(e,key=lambda j:hp(foes[j]))
                act=6+idx(target)
            else:
                targetpos=self.anchor
                if u['unit_type_id']==73 and ranged and dist(u['position'],self.anchor)<3 and foes:
                    targetpos=min(foes.values(),key=lambda v:dist(v['position'],self.anchor))['position']
                act,_=tools.move_toward(s,a,targetpos,1)
                if dist(u['position'],targetpos)<1.5:act=1
            if act!=orders[idx(a)]:self.telemetry['overrides'][a]=['rendezvous',orders[idx(a)],act]
            orders[idx(a)]=act
    def evade(self,s,live,foes,orders):
        if not foes:return
        base=orders.copy();alerts={}
        for a,u in live.items():
            origin=u['position'];typeid=u['unit_type_id']
            es=[e for e,v in foes.items() if (self.track.follow[e]==a or self.variant=='all_kite') and dist(origin,v['position'])<=reach(v,u)+2.7]
            if not es:continue
            support={e:sum(tools.legal_shot(s,b,e) for b in live if b!=a) for e in es}
            if typeid==73 and max(support.values(),default=0)<2:continue
            ready=u['weapon_cooldown_loops']<=8
            shoots=[e for e in foes if tools.legal_shot(s,a,e)]
            # A healthy available shooter normally retains its volley. Allow
            # sustained evasion if two pursuers converge and teammates can cover.
            frac=hp(u)/(u['max_health']+u['max_shield'])
            if ready and shoots and not (self.variant in ('drag','cover_drag') and len(es)>=2 and max(support.values())>=2 and frac<.56):
                continue
            if self.variant!='all_kite' and max(support.values())==0 and (typeid==73 or not any(foes[e]['unit_type_id']==73 for e in es)):continue
            target=tools.attack_target(base,a)
            def val(pos):
                danger=0.
                for e in es:
                    foe=foes[e];diff=dist(pos,foe['position'])-reach(foe,u)
                    danger+=min(4.,max(0.,2.-diff))*(2 if foe['unit_type_id']==73 else 1.0)
                edge=min(pos[0],pos[1],32-pos[0],32-pos[1])
                allies=[v['position'] for b,v in live.items() if b!=a]
                nearfriend=min((dist(pos,v) for v in allies),default=0.)
                reach_next=min((max(0.,dist(pos,v['position'])-min(reach(u,v),s['relations'][a][e]['smac_attack_distance_limit'])) for e,v in foes.items()),default=0.)
                return -danger-.35*max(0.,1.5-edge)-.30*reach_next-.20*max(0.,nearfriend-5.5)
            options=[(val(pos),act) for act,pos in tools.destinations(s,a)]
            if not options:continue
            sc,act=max(options)
            if sc<=val(origin)+.18:continue
            if typeid==73 and self.variant=='all_kite':continue
            if base[idx(a)]==act:continue
            enemy=max(es,key=lambda e:(support[e],-dist(foes[e]['position'],origin)))
            alerts[a]=enemy;orders[idx(a)]=act
            self.telemetry['overrides'][a]=['evade',base[idx(a)],act,enemy,support[enemy]]
        if self.variant=='cover_drag' and alerts:
            for a,u in live.items():
                if a in alerts or u['weapon_cooldown_loops']>8:continue
                es=[e for e in alerts.values() if tools.legal_shot(s,a,e)]
                if not es:continue
                old=tools.attack_target(base,a)
                if old in foes and hp(foes[old])<=tools.combat.attack_budget(s,a,old):continue
                e=min(es,key=lambda j:hp(foes[j]));orders[idx(a)]=6+idx(e)
                self.telemetry['overrides'][a]=['cover',base[idx(a)],orders[idx(a)],e]
