"""Joint allocation of the next legal ready volley in the SMACv2 Protoss game."""
import itertools
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giant
from current.skills.damage_model import expected_attack_damage_details
from current.skills.movement_scoring import engagement_reach
RANGE={4:7.,73:.1,74:6.};INTERVAL={4:35.,73:19.,74:30.}
def budget(a,b):
    kind=a['unit_type_id'];other=b['unit_type_id'];shield=b['shield']>1
    if kind==73:return 16 if shield else 14
    if kind==74:return (13 if other==73 else 18)-(0 if shield else 1)
    return (30 if other==73 else 20)-(0 if shield else 2)
def collateral(a,b,c):
    dx=b[0]-a[0];dy=b[1]-a[1];length=max(.1,math.hypot(dx,dy));x,y=c[0]-b[0],c[1]-b[1]
    return max(0,1-abs(dx*x+dy*y)/length/1.35)*max(0,1-abs(dx*y-dy*x)/length/2.)
class TeamPolicy:
    def __init__(self,variant):
        self.base=giant.Incumbent();self.variant=variant;self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];old=self.base.act(payload,base_actions);out=old.copy()
        f=s['visible_enemies'];live={a:u for a,u in s['allies'].items() if u['alive']}
        keys=list(f);n=len(keys)
        if n<=1:return old
        ready={a:[e for e in f if s['relations'][a][e]['smac_attack_available'] and s['relations'][a][e]['in_weapon_range']]
               for a,u in live.items() if u['weapon_cooldown_loops']<=s['step_mul']}
        options={a:v for a,v in ready.items() if v}
        if len(options)<2 or not any(len(v)>1 for v in options.values()):return old
        health=[giant.hp(f[e]) for e in keys]
        value=[];power=[]
        for e in keys:
            enemy=f[e];p=0.;threat=0.
            for a,ally in live.items():
                r=s['relations'][a][e];reach=RANGE[ally['unit_type_id']]+ally['radius']+enemy['radius']
                eta=max(0,r['distance']-reach)/1.2
                p+=budget(ally,enemy)*(8/INTERVAL[ally['unit_type_id']])/(1+eta)**1.3
                if r['in_enemy_weapon_range']:
                    threat=max(threat,budget(enemy,ally)*8/INTERVAL[enemy['unit_type_id']])
            if self.variant=='volley_giant' and enemy['unit_type_id']==4:threat*=2.1
            value.append(2.5+threat);power.append(max(p,1.))
        actors=list(options)
        pieces={}
        for a in actors:
            u=live[a]
            for e in options[a]:
                vals=[0.]*n;idx=keys.index(e);vals[idx]=budget(u,f[e])
                if u['unit_type_id']==4:
                    for j,q in enumerate(keys):
                        if q!=e: vals[j]=.8*collateral(u['position'],f[e]['position'],f[q]['position'])*budget(u,f[q])
                pieces[a,e]=vals
        best=None
        for assignment in itertools.product(*[options[a] for a in actors]):
            damage=[0.]*n;changes=0
            for a,e in zip(actors,assignment):
                changes+=old[giant.idx(a)]!=giant.shot(e)
                part=pieces[a,e]
                for j in range(n):damage[j]+=part[j]
            reward=-changes*1.3
            for j,d in enumerate(damage):
                if not d:continue
                h=health[j];use=min(h,d)
                # The residual next-volley time estimates how soon the enemy's DPS can be removed.
                before=h/power[j];after=(h-use)/power[j]
                reward+=.75*use+value[j]*(20/(2+after)-20/(2+before))
                if d>=h:reward+=(36 if self.variant=='volley_finish' else 23)+value[j]*3.
            if best is None or reward>best[0]:best=(reward,assignment)
        for a,e in zip(actors,best[1]):out[giant.idx(a)]=giant.shot(e)
        self.telemetry={'base':old,'selected':out,'ready':len(actors)}
        return out
