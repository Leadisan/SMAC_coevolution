"""First threatened frontliner, one named helper, one move at most in native SMAC."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'artifacts/races_20261121/specialist'))
sys.path.insert(0, str(HERE.parent/'conditional'))
from giant_cover_switch import TeamPolicy as Incumbent
from choices import MAX_HP, RADIUS, compact, gap, hp, ix, reachable, choose

SPEED = {4: 1.125, 73: 1.125, 74: 1.4765625}
DIR = {2: (0,1), 3: (0,-1), 4: (1,0), 5: (-1,0)}
ARMS = ['control','near_now','near_wait','backup_now','backup_wait']

def route(f, helper, enemy):
    us, foes = f['allies'],f['visible_enemies']
    if helper not in us or enemy not in foes:
        return None
    u, target = us[helper], foes[enemy]
    start = gap(u,target)
    if start <= .05 or start > 12:
        return None
    options = []
    for action,(dx,dy) in DIR.items():
        if not f['masks'][ix(helper)][action]:
            continue
        q = [u[1][0] + dx*SPEED[u[0]], u[1][1] + dy*SPEED[u[0]]]
        projected = [u[0], q, *u[2:]]
        gain = start-gap(projected,target)
        if gain < .15:
            continue
        crowd = sum(max(0,RADIUS[u[0]]+RADIUS[v[0]]-math.dist(q,v[1])) for b,v in us.items() if b!=helper)
        exposure = sum(gap(e,projected)<=.05 for e in foes.values())
        score = min(gain,start) - .40*crowd - .12*exposure
        options.append((score,gain,-action))
    if not options:
        return None
    _,gain,negative_action = max(options)
    eta = max(start/SPEED[u[0]],u[4]/8)
    return {'action':-negative_action,'gap':start,'eta':eta,'gain':gain}

def first_window(f):
    us, foes = f['allies'],f['visible_enemies']
    if len(us)!=5 or len(foes)<2:
        return None
    subjects=[]
    for a,u in us.items():
        threats=[e for e,v in foes.items() if gap(v,u)<=.05]
        if len(threats)<2:
            continue
        if any(v[4]<=8 and any(reachable(f,h,e) for e in threats) for h,v in us.items() if h!=a):
            continue
        subjects.append((-len(threats),hp(u)/MAX_HP[u[0]],a,threats))
    for negative_count,ratio,subject,threats in sorted(subjects):
        targets=sorted(threats,key=lambda e:(gap(foes[e],us[subject]),hp(foes[e]),e))
        for enemy in targets:
            routes={a:plan for a in us if a!=subject and (plan:=route(f,a,enemy))}
            if not routes:
                continue
            candidates=sorted(routes,key=lambda a:(routes[a]['eta'], -hp(us[a])/MAX_HP[us[a][0]],a))
            helpers=candidates[:2]
            feat={'step':f['step'],'pressure':-negative_count,'visible':len(foes),'victim_hp':round(ratio,3),
                  'victim_ranged':int(us[subject][0]!=73),'subject_giant':int(us[subject][0]==4),
                  'threat_ranged':int(foes[enemy][0]!=73),'helpers':len(routes)}
            for i in (0,1):
                a=helpers[i] if len(helpers)>i else None
                feat.update({f'h{i}_eta':round(routes[a]['eta'],3) if a else 32.,
                             f'h{i}_hp':round(hp(us[a])/MAX_HP[us[a][0]],3) if a else 0.,
                             f'h{i}_melee':int(bool(a and us[a][0]==73)),
                             f'h{i}_shot':int(bool(a and f['actions'][ix(a)]>=6)),
                             f'h{i}_cover':sum(gap(e,us[a])<=.05 for e in foes.values()) if a else 0,
                             f'h{i}_same':int(bool(a and routes[a]['action']==f['actions'][ix(a)]))})
            return {'step':f['step'],'subject':subject,'target':enemy,'helpers':helpers,'features':feat}
    return None

def actual(f,bound,arm):
    i=int(arm.startswith('backup'))
    if i>=len(bound['helpers']) or bound['subject'] not in f['allies'] or bound['target'] not in f['visible_enemies']:
        return None
    h=bound['helpers'][i];e=bound['target'];subject=bound['subject']
    if gap(f['visible_enemies'][e],f['allies'][subject])>1.0:
        return None
    path=route(f,h,e)
    if not path:
        return None
    return ix(h),path['action']

class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent('giant_cover_switch')
        self.variant=variant
        self.tree=json.loads((HERE/'tree.json').read_text()) if variant=='learned' else None
        self.bound=None
        self.selected=None
        self.step=0
        self.tried=False
        self.telemetry={}

    def act(self,payload,base):
        self.step+=1
        orders=self.base.act(payload,base)
        if self.tried:
            return orders
        state=payload['state']
        f=compact(state,orders,self.step)
        for a in f['allies']:
            for entry in state['movement_candidates'][a]:
                action=int(entry)
                if action in DIR:
                    f['masks'][ix(a)][action]=True
        if self.bound is None:
            self.bound=first_window(f)
            if self.bound is None:
                return orders
            self.selected=choose(self.tree,self.bound['features']) if self.tree else self.variant
        self.telemetry={'binding':self.bound,'skill':self.selected}
        if self.selected=='control':
            self.tried=True
        elif self.step==self.bound['step']+int(self.selected.endswith('wait')):
            self.tried=True
            pair=actual(f,self.bound,self.selected)
            if pair:
                i,act=pair
                self.telemetry.update(actor=i,old=orders[i],new=act)
                orders=orders.copy()
                orders[i]=act
        return orders
