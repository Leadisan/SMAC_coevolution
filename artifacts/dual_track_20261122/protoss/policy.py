"""Protoss controllers on public observations. Bind an understudy to a firing lane before the lead leaves."""
from pathlib import Path
import sys
import json
from math import dist
HERE=Path(__file__).resolve().parent
ARCH=HERE.parents[1]/'cycle_20261122/protoss'
sys.path.insert(0,str(ARCH))
sys.path.insert(0,str(HERE))
import importlib.util
feature_spec=importlib.util.spec_from_file_location("dual_protoss_features",HERE/"features.py")
feat=importlib.util.module_from_spec(feature_spec)
feature_spec.loader.exec_module(feat)
from public import giant_cover_switch,to_row
from teamwork import load

def lead_candidates(row,old,previous):
    us=row['allies'];foes=row['visible_enemies'];pool=[]
    for a,u in us.items():
        i=int(a[1:]);command=old[i]
        if command<6:continue
        e='e'+str(command-6)
        if e not in foes:continue
        v=foes[e]
        if feat.gap(u,v)>.25:continue
        damage=max(0,previous.get(a,feat.hp(u))-feat.hp(u))
        pressure=feat.nearby(row,a)
        if pressure==0 or (pressure==1 and damage<5):continue
        for b,w in us.items():
            j=int(b[1:])
            if a==b or w[0]==73:continue
            gap=feat.gap(w,v)
            if not .05<gap<=3.6 or w[4]>24:continue
            if w[4]<=8 and any(feat.gap(w,x)<=0 for x in foes.values()):continue
            score=2*min(3,pressure)+min(damage/9,3)-gap-.04*w[4]-.012*feat.hp(u)
            pool.append((score,a,b,e))
    return sorted(pool,reverse=True)

def approach(row,helper,front,target,guard):
    us=row['allies'];foes=row['visible_enemies']
    w=us[helper];v=foes[target];i=int(helper[1:])
    gap=feat.gap(w,v)
    if gap<=.05:
        if w[4]<=8:
            return 6+int(target[1:]) if row['masks'][i][6+int(target[1:])] else 1
        return None
    speed=1.125 if w[0]==4 else 1.477
    def grade(p):
        separation=dist(p,us[front][1]);blocking=sum(max(0.,feat.SIZES[q[0]]+feat.SIZES[w[0]]+.15-dist(p,q[1])) for a,q in us.items() if a!=helper)
        risk=sum(feat.gap(x,w)-dist(w[1],x[1])+dist(p,x[1])<=0 for x in foes.values())
        return max(0.,feat.gap(w,v,p))+.85*blocking+.2*max(0.,1.65-separation)+(1.1 if guard else .25)*risk
    base=grade(w[1]);opts=[]
    for cmd,(dx,dy) in feat.DIR.items():
        if row['masks'][i][cmd]:
            p=(w[1][0]+speed*dx,w[1][1]+speed*dy)
            opts.append((grade(p),cmd))
    if not opts:return None
    val,cmd=min(opts)
    return cmd if val<base-.16 else None

class Handoff:
    def __init__(self,guard):
        self.guard=guard;self.previous={};self.slot=None;self.last_cd=None;self.seen=False
    def apply(self,row,old):
        us=row['allies'];foes=row['visible_enemies'];prev=self.previous;self.previous={a:feat.hp(u) for a,u in us.items()}
        entry=False
        if self.slot is None:
            if self.seen:return old,{}
            for score,front,helper,target in lead_candidates(row,old,prev):
                cmd=approach(row,helper,front,target,self.guard)
                if cmd is None or cmd==old[int(helper[1:])]:continue
                self.slot=(front,helper,target,row['step']);self.seen=True;entry=True;break
        if not self.slot:return old,{}
        front,helper,target,start=self.slot
        meta=dict(front=front,helper=helper,target=target,entry=entry)
        if front not in us or helper not in us or target not in foes:
            self.slot=None;return old,dict(meta,exit='bound_unit_lost')
        u=us[helper];i=int(helper[1:])
        fired=self.last_cd is not None and u[4]>max(0,self.last_cd-8)+.5
        self.last_cd=u[4]
        if fired or row['step']-start>=4:
            self.slot=None;return old,dict(meta,exit='fired' if fired else 'timeout')
        if self.guard and not entry and old[i]>=6 and old[i] != 6+int(target[1:]) and u[4]<=8:
            self.slot=None;return old,dict(meta,exit='retain_other_shot')
        cmd=approach(row,helper,front,target,self.guard)
        if cmd is None:return old,dict(meta,exit=None,changed=False)
        out=old.copy();out[i]=cmd
        return out,dict(meta,changed=out!=old,cmd=cmd)

class TeamPolicy:
    def __init__(self,variant):
        self.inc=giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.variant=variant;self.actors={};self.rejected=set();self.held=None
        if variant in ('combined','dispatch'):
            self.tree=json.loads((HERE/'tree.json').read_text())['tree']
            self.actors={a:load(mod).TeamPolicy(a) for a,mod in [('protected_quorum','protected_quorum'),('duo_chain','endgame_stack')]}
        guarded=variant=='guarded' or variant in ('initiative','combined') and json.loads((HERE/'skill.json').read_text())['variant']=='guarded'
        self.handoff=Handoff(guarded)
    def act(self,payload,base):
        old=self.inc.act(payload,base)
        row=to_row(payload)
        plan=old;self.telemetry={}
        if self.actors:
            if self.held:
                plan=self.actors[self.held].act(payload,base);self.telemetry['held']=self.held
            else:
                offers=[]
                for a,actor in self.actors.items():
                    if a in self.rejected:continue
                    chosen=actor.act(payload,base)
                    if chosen==old:continue
                    f,h,t=feat.extract(row,old,chosen,a);l=feat.leaf(self.tree,f)
                    self.telemetry.setdefault('offers',{})[a]=dict(unit=h,target=t,value=l['value'],support=l['n'])
                    self.rejected.add(a)
                    if l['value']>0:offers.append((l['value'],a,chosen))
                if offers:
                    _,self.held,plan=max(offers);self.telemetry['held']=self.held
        if self.variant!='dispatch':
            plan,meta=self.handoff.apply(row,plan)
            if meta:self.telemetry['handoff']=meta
        return plan
