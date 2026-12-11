"""Protoss research options using only per-decision public unit and movement observations."""
from pathlib import Path
import math
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/specialist'))
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/protoss'))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import Track,reach,idx
from current.skills.movement_scoring import predicted_move

def vitality(u): return u['health']+u['shield']
def shot(u,v):
    if u['unit_type_id']==73: return 14 if v['shield']==0 else 16
    if u['unit_type_id']==4:return (28 if v['unit_type_id']==73 else 18) if v['shield']==0 else (30 if v['unit_type_id']==73 else 20)
    return (13 if v['unit_type_id']==73 else 18)-int(v['shield']==0)

def legal(state,actor):return [e for e,r in state['relations'][actor].items() if r['smac_attack_available'] and r['in_weapon_range']]

def firing_line(s,old,live,foes,mode):
    if mode=='end_focus' and (len(live)>3 or len(foes)>3):return old
    legal_by={a:legal(s,a) for a in live}
    target_by={e:[a for a in live if e in legal_by[a] and live[a]['weapon_cooldown_loops']<=8] for e in foes}
    out=old.copy()
    assigned=set()
    # Stable ordering by time to kill; both immediate damage and future reach matter.
    def rank(e):
        v=foes[e]; available=target_by[e]; damage=sum(shot(live[a],v) for a in available)
        threatening=sum(reach(v,u)>=math.dist(v['position'],u['position']) for u in live.values())
        return (vitality(v)/max(damage,1)-.23*threatening-.35*(v['unit_type_id']==4),vitality(v),e)
    for e in sorted(foes,key=rank):
        if mode=='giant_lock':
            actors=[a for a in target_by[e] if live[a]['unit_type_id']==4 and old[idx(a)]==1 and
                    any(old[idx(b)]==6+idx(e) for b in live if b!=a)]
        else:actors=target_by[e]
        best=sorted((a for a in actors if a not in assigned),key=lambda a:(len(legal_by[a]),live[a]['weapon_cooldown_loops'],a))
        spent=0
        for a in best:
            if spent>=vitality(foes[e])+1:break
            assigned.add(a);out[idx(a)]=6+idx(e);spent+=shot(live[a],foes[e])
    return out

class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent('giant_cover_switch')
        self.track=Track()
        self.variant=variant; self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];old=self.base.act(payload,base_actions);self.track.update(s)
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        new=old.copy()
        if foes:
            if self.variant in ('end_focus','giant_lock','line_focus'):
                new=firing_line(s,old,live,foes,self.variant)
            else:
                candidates=[]
                for a,u in live.items():
                    if u['unit_type_id']==73 or (self.variant=='late_orbit' and len(live)>3):continue
                    near={e:v for e,v in foes.items() if self.track.follow.get(e)==a and math.dist(v['position'],u['position'])<reach(v,u)+3.1}
                    if not near:continue
                    if self.variant=='screen_orbit' and len(near)<2 and (u['weapon_cooldown_loops']<=8 or all(v['unit_type_id']!=73 for v in near.values())):continue
                    if not any(legal(s,b) for b in live if b!=a) and not (len(live)==1 and all(v['unit_type_id']==73 for v in near.values())):continue
                    if legal(s,a) and u['weapon_cooldown_loops']<=5 and len(near)<3:continue
                    origin=u['position']
                    def value(pos):
                        margins=[math.dist(pos,v['position'])-reach(v,u) for v in near.values()]
                        edge=min(pos[0],pos[1],32-pos[0],32-pos[1])
                        contact=min((math.dist(pos,v['position'])-reach(u,v) for v in foes.values()),default=10)
                        # Stay within a shot of reacquisition, allow lateral kiting near boundaries.
                        return sum(max(-2,min(2.5,m)) for m in margins)/len(margins)+.28*min(3.,edge)-.44*max(0,contact-.55)
                    options=[(value(predicted_move(s,a,int(d))['destination']),int(d)) for d in s['movement_candidates'][a]]
                    if not options:continue
                    best,cmd=max(options);gain=best-value(origin)
                    if gain>.22 and cmd!=old[idx(a)]:candidates.append((len(near),gain,a,cmd))
                if candidates:
                    _,_,a,cmd=max(candidates);new[idx(a)]=cmd
        self.telemetry=dict(variant=self.variant,changed=[a for a in live if new[idx(a)]!=old[idx(a)]])
        return new
