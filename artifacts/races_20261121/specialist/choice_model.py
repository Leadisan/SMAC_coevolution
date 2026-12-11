"""Estimate a conditional choice between a ranged unit's order and native acquisition."""
from pathlib import Path
import math
import sys
from functools import lru_cache
import json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import blend
import feedback_gate

def features(ally,foe,a,order):
    u=ally[a];kind,pos,h,sh,cd=u
    if not foe:return None
    e=min(foe,key=lambda e:math.dist(foe[e][1],pos))
    target=foe.get('e'+str(order-6),foe[e])
    near=math.dist(pos,foe[e][1]);gap=math.dist(pos,target[1])
    peers=[v for b,v in ally.items() if b!=a]
    return dict(kind=kind,mode='fire' if order>=6 else 'move',
                nearest=near,enemy_kind=foe[e][0],ready=cd,risk=sum(math.dist(pos,v[1])<7.4 for v in foe.values()),
                target_hp=target[2]+target[3],own_hp=h+sh,allies=len(ally),seen=len(foe),
                support=sum(math.dist(pos,v[1])<6. for v in peers),gap=gap)
def select(m,f):
    while 'key' in m:m=m['left'] if f[m['key']]<=m['cut'] else m['right']
    return m
@lru_cache()
def load():return json.loads((HERE/'choice_model.json').read_text())
class TeamPolicy:
    def __init__(self,variant):
        self.base=blend.TeamPolicy('blend');self.variant=variant;self.telemetry={};self.used=set()
    def act(self,payload,base_actions):
        s=payload['state'];old=self.base.act(payload,base_actions);out=old.copy()
        ally=feedback_gate.slim(s,'allies');foe=feedback_gate.slim(s,'visible_enemies')
        if not foe:return out
        for a,u in ally.items():
            i=int(a[1:]);k=u[0];o=out[i]
            if k not in (4,74) or a in self.used:continue
            # Candidate firing order comes from the existing typed skill router,
            # allowing the trained selector to veto unnecessary standing.
            alternative=base_actions[i] if o==1 else o
            if alternative<2:continue
            f=features(ally,foe,a,alternative)
            arm=load().get(str(k)+'_'+f['mode'])
            if arm is None:continue
            leaf=select(arm,f)
            if leaf['decision']=='keep':continue
            if leaf['decision']=='stop' and (u[4]>8 or not any(r['in_weapon_range'] for r in s['relations'][a].values())):continue
            if leaf['decision']=='stop' and o==1:continue
            self.used.add(a)
            out[i]=1 if leaf['decision']=='stop' else alternative
            if self.variant=='first_choice':self.used.update(ally);break
        self.telemetry={'base':old,'changed':out!=old};return out
