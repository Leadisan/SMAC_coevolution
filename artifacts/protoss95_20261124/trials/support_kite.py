"""Re-evaluate only the fighters which opponents visibly follow; compare stay/peel in supported fire."""
from pathlib import Path
import math, sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/specialist'))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import Track,idx,reach
from current.skills.movement_scoring import predicted_move

def hp(u):return u['health']+u['shield']
def pos(u):return u['position']
def range_gap(a,b,p=None):return math.dist(pos(a) if p is None else p,pos(b))-reach(a,b)
def damage(a,b):
    k=a['unit_type_id']
    if k==73:return 15
    if k==74:return 13 if b['unit_type_id']==73 else 18
    return 30 if b['unit_type_id']==73 else 20
def moves(s,a):return [(int(j),list(predicted_move(s,a,int(j))['destination'])) for j in s['movement_candidates'][a]]
class TeamPolicy:
    def __init__(self,mode):
        self.mode=mode
        self.base=Incumbent('giant_cover_switch');self.track=Track();self.telemetry={};self.step=0
    def act(self,payload,base_actions):
        s=payload['state'];self.step+=1
        out=self.base.act(payload,base_actions);self.track.update(s)
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        events={}
        for a,u in live.items():
            near=[e for e,v in foes.items() if self.track.follow.get(e)==a and range_gap(v,u)<3.2]
            if not near:continue
            native=[e for e in foes if range_gap(u,foes[e])<=.05]
            permit=[e for e in native if s['relations'][a][e]['smac_attack_available']]
            close_pursuers=[e for e in near if range_gap(foes[e],u)<1.5]
            if not close_pursuers:continue
            supports=[(b,v,e) for b,v in live.items() if b!=a for e in close_pursuers if range_gap(v,foes[e])<2.0]
            if not supports:
                if len(live)>1 or not all(foes[e]['unit_type_id']==73 for e in near) or u['unit_type_id']!=74:continue
            incoming=sum(damage(foes[e],u) for e in close_pursuers)
            cd=u['weapon_cooldown_loops']
            if self.mode=='preserve' and cd<=9 and native and hp(u)>incoming+3:continue
            if self.mode=='flee_wounded' and hp(u)>.55*(u['max_health']+u['max_shield']) and len(close_pursuers)<3:continue
            if self.mode=='shield_bank' and u['shield']>.45*u['max_shield'] and len(close_pursuers)<2:continue
            if len(close_pursuers)==1 and u['unit_type_id']==73 and hp(u)>65:continue
            if permit and cd<=7 and any(hp(foes[e])<=damage(u,foes[e]) for e in permit):continue
            def value(p):
                margins=[math.dist(p,pos(foes[e]))-reach(foes[e],u) for e in near]
                avoided=sum(min(3.,max(-2.5,m)) for m in margins)/len(margins)
                edge=min(p[0],p[1],32-p[0],32-p[1])
                cover=min((math.dist(p,pos(v)) for _,v,_ in supports),default=3)
                own_gap=min((math.dist(p,pos(foes[e]))-reach(u,foes[e]) for e in near),default=8)
                return avoided+.22*min(edge,3)-.2*max(0,cover-4.)-.30*max(0,own_gap-1.15)
            choices=[(value(p),j) for j,p in moves(s,a)]
            if not choices:continue
            score,j=max(choices)
            if score>value(pos(u))+.18 and j!=out[idx(a)]:
                events[a]=[out[idx(a)],j,near];out[idx(a)]=j
        self.telemetry={'study':self.mode,'changed':events}
        return out
