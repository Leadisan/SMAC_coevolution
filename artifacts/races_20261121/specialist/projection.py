"""Short SC2 combat model for choosing a focus target from publicly visible contacts."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giant
from volley import budget,collateral
RANGE={4:7,73:.1,74:6}
SPEED={4:1.125,73:1.125,74:1.477}
PERIOD={4:36,73:19,74:28}
def hit(a,b):
    typ=a[4];target=b[4]
    return (16 if b[5]>0 else 14) if typ==73 else ((18 if target!=73 else 13)-(b[5]<=0) if typ==74 else (30 if target==73 else 20)-2*(b[5]<=0))

def simulate(friendly,foe,original,primary,horizon,enemy_shift):
    army=[x.copy() for x in friendly+foe];n=len(friendly);roles=[range(n),range(n,len(army))]
    initial=[(u[2],u[0],u[1]) for u in army]
    focus={}
    for j in roles[1]:
        e=army[j]
        focus[j]=min(roles[0],key=lambda i:math.hypot(e[0]-army[i][0],e[1]-army[i][1])+
                     enemy_shift*(army[i][2]/max(army[i][8],1)))
    for t in range(horizon):
        damage=[0.]*len(army);moves={}
        for s in (0,1):
            own,opp=roles[s],roles[1-s]
            for i in own:
                u=army[i]
                if u[2]<=0:continue
                valid=[j for j in opp if army[j][2]>0]
                if not valid:continue
                distances={j:math.hypot(u[0]-army[j][0],u[1]-army[j][1]) for j in valid}
                ready=[j for j in valid if distances[j]<=RANGE[u[4]]+u[6]+army[j][6]]
                if s==1:
                    j=focus.get(i)
                    if j not in valid:j=focus[i]=min(valid,key=distances.get)
                else:
                    j=primary
                    if j not in ready:
                        closest=lambda j: ((army[j][2]/max(1.,hit(u,army[j])))**.65+distances[j]*.6)
                        j=min(ready,key=closest) if ready else j if j in valid else min(valid,key=distances.get)
                    if t==0 and primary is None:
                        act=original[i]
                        if act<6:
                            if act in (2,3,4,5):
                                dx,dy={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}[act];moves[i]=(dx*SPEED[u[4]],dy*SPEED[u[4]])
                                continue
                        else:
                            selected=next((k for k in valid if army[k][7]==act-6),None)
                            if selected is not None:j=selected
                u[3]-=8
                if j in ready:
                    if u[3]<=0:
                        u[3]=max(0.,u[3]+8)+PERIOD[u[4]]-8
                        damage[j]+=hit(u,army[j])
                        if u[4]==4:
                            for k in valid:
                                if k!=j:damage[k]+=.75*hit(u,army[k])*collateral(u[:2],army[j][:2],army[k][:2])
                    continue
                dst=army[j];d=max(.01,distances[j]);step=min(SPEED[u[4]],d)
                moves[i]=((dst[0]-u[0])*step/d,(dst[1]-u[1])*step/d)
        for i,(dx,dy) in moves.items():
            u=army[i];u[0]+=dx;u[1]+=dy
        for i,d in enumerate(damage):
            army[i][2]=max(0.,army[i][2]-d);army[i][5]=max(0.,army[i][5]-d)
    def team(group):
        return sum((u[2]-initial[i][0])*(1.18 if u[4]==4 else 1) -
                   (43 if u[4]!=4 else 73)*(u[2]<=0) for i in group for u in [army[i]])
    return team(roles[0])-team(roles[1])

class TeamPolicy:
    def __init__(self,variant):
        self.base=giant.Incumbent();self.variant=variant;self.primary=None;self.ttl=0;self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];old=self.base.act(payload,base_actions);out=old.copy()
        allies={k:v for k,v in s['allies'].items() if v['alive']};foes=s['visible_enemies']
        if len(foes)<2 or len(allies)<2:
            self.primary=None;self.ttl=0;return old
        choices={a:[e for e in foes if s['relations'][a][e]['in_weapon_range'] and s['relations'][a][e]['smac_attack_available']] for a in allies}
        options=[e for e in foes if sum(e in targets for targets in choices.values())>=2]
        if not options:return old
        if self.primary not in foes or self.ttl<=0:
            own_keys=list(allies);enemy_keys=list(foes)
            def unit(k,u,enemy):
                return [*u['position'],giant.hp(u),PERIOD[u['unit_type_id']]*.32 if enemy else u['weapon_cooldown_loops'],u['unit_type_id'],u['shield'],u['radius'],giant.idx(k),u['max_health']+u['max_shield']]
            aa=[unit(k,v,False) for k,v in allies.items()];bb=[unit(k,v,True) for k,v in foes.items()]
            horizon=8 if self.variant=='project8' else 12
            original=[old[giant.idx(k)] for k in allies]
            score=lambda key:simulate(aa,bb,original,len(aa)+enemy_keys.index(key) if key else None,horizon,0)
            ref=score(None);ranked=[(score(e),e) for e in options];best,e=max(ranked)
            self.primary=e if best>=ref+(18 if self.variant=='project12' else 8) else None
            self.ttl=3 if self.primary else 1
        self.ttl-=1
        if self.primary:
            for a,targets in choices.items():
                i=giant.idx(a);u=allies[a]
                if self.primary not in targets or u['weapon_cooldown_loops']>8:continue
                prev='e'+str(old[i]-6) if old[i]>=6 else None
                if prev in targets and giant.hp(foes[prev])<=budget(u,foes[prev]):continue
                out[i]=giant.shot(self.primary)
        self.telemetry={'primary':self.primary,'base':old}
        return out
