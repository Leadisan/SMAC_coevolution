"""Bounded executable Protoss skills proposed by GLM-5.4 on development traces."""
from pathlib import Path
import math
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"artifacts/races_20261121/specialist"))
import giant_cover_switch
from micro import tools, reach

RANGED={4,74}
def index(k):
    return int(k[1:])
def distance(a,b):
    return math.dist(a,b)
def avg(points):
    return tuple(sum(p[i] for p in points)/len(points) for i in (0,1))
def shot(e):
    return 6+index(e)
def toward(s,a,point,old):
    return tools.move_toward(s,a,point,old)[0]
def hp(u):
    return u["health"]+u["shield"]
def fraction(u):
    return hp(u)/(u["max_health"]+u["max_shield"])
def risks(s,a,pos):
    u=s["allies"][a]
    return sum(distance(pos,f["position"])<=reach(f,u) for f in s["visible_enemies"].values())

class TeamPolicy:
    def __init__(self,variant):
        if variant not in ("crossfire54","east54","relative54"):
            raise ValueError(variant)
        self.mode=variant
        self.base=giant_cover_switch.TeamPolicy("giant_cover_switch")
        self.step=0
        self.binding=None
        self.age=0
        self.safe=0
        self.unready=0
        self.telemetry={}

    def crossfire(self,s,live,foes,cmd):
        if self.binding is None:
            if len(live)!=3 or not foes:
                return
            actors=sorted(live,key=lambda a:(fraction(live[a]),a))
            for a in actors:
                if fraction(live[a])>=.40 or not risks(s,a,live[a]["position"]):
                    continue
                pair=[b for b in actors if b!=a]
                if any(live[b]["unit_type_id"] not in RANGED or live[b]["weapon_cooldown_loops"]>8 for b in pair):
                    continue
                e=min(foes,key=lambda k:(hp(foes[k]),distance(foes[k]["position"],live[a]["position"]),
                      min(distance(foes[k]["position"],live[b]["position"]) for b in pair),k))
                self.binding=(a,*pair,e)
                self.age=self.safe=self.unready=0
                break
        if self.binding is None:
            return
        a,b,c,e=self.binding
        if any(x not in live for x in (a,b,c)) or e not in foes or self.age>=30:
            self.binding=None
            return
        self.safe=self.safe+1 if not risks(s,a,live[a]["position"]) else 0
        self.unready=self.unready+1 if all(live[k]["weapon_cooldown_loops"]>8 for k in (b,c)) else 0
        if self.safe>=2 or self.unready>=2:
            self.binding=None
            return
        self.age+=1
        anchor=avg([live[b]["position"],live[c]["position"]])
        candidates=[(risks(s,a,pos),distance(pos,anchor),act) for act,pos in tools.destinations(s,a)]
        p=live[a]["position"]
        if candidates:
            risk,progress,act=min(candidates)
            if progress+.1<distance(p,anchor) and risk<=risks(s,a,p):
                cmd[index(a)]=act
        for shooter in (b,c):
            j=index(shooter)
            if s["relations"][shooter][e]["smac_attack_available"]:
                cmd[j]=shot(e)
            else:
                cmd[j]=toward(s,shooter,foes[e]["position"],cmd[j])

    def probe(self,s,live,foes,cmd):
        relative=self.mode=="relative54"
        if self.binding is None:
            if self.step!=6 or len(live)!=5:
                return
            stalkers=[a for a,v in live.items() if v["unit_type_id"]==74]
            if not stalkers or len(foes)>=3:
                return
            dest=avg([v["position"] for v in foes.values()]) if foes else s["search_location"]
            a=min(stalkers,key=lambda k: (distance(live[k]["position"],dest),k))
            b=min((k for k in live if k!=a),key=lambda k:(distance(live[k]["position"],live[a]["position"]),k))
            self.binding=(a,b)
        a,b=self.binding
        if not all(k in live for k in (a,b)) or len(foes)>=3 or self.age>=6 or live[a]["shield"]<.5*live[a]["max_shield"]:
            self.binding=None
            return
        self.age+=1
        pa,pb=live[a]["position"],live[b]["position"]
        # The absolute-coordinate branch is deliberately kept as a paired control.
        e=min(foes,key=lambda k:(distance(foes[k]["position"],pa),k)) if foes else None
        if e is not None and s["relations"][a][e]["smac_attack_available"]:
            cmd[index(a)]=shot(e)
        elif not relative:
            if 4 in {i for i,_ in tools.destinations(s,a)}:
                cmd[index(a)]=4
        else:
            goal=foes[e]["position"] if e else s["search_location"]
            moves=[(distance(pos,goal),act) for act,pos in tools.destinations(s,a) if distance(pos,pb)<=max(4.,distance(pa,pb)) and risks(s,a,pos)<=risks(s,a,pa)]
            if moves and min(moves)[0]+.1<distance(pa,goal):
                cmd[index(a)]=min(moves)[1]
        if e is not None and s["relations"][b][e]["smac_attack_available"]:
            cmd[index(b)]=shot(e)
        elif distance(pa,pb)>2:
            cmd[index(b)]=toward(s,b,pa,cmd[index(b)])
        if not relative:
            for k in live:
                if k not in (a,b):cmd[index(k)]=1

    def act(self,payload,base_actions):
        s=payload["state"]
        base=self.base.act(payload,base_actions)
        cmd=list(base)
        live={k:v for k,v in s["allies"].items() if v["alive"]}
        self.step+=1
        if self.mode=="crossfire54":self.crossfire(s,live,s["visible_enemies"],cmd)
        else:self.probe(s,live,s["visible_enemies"],cmd)
        self.telemetry={"option":self.mode,"binding":self.binding,"age":self.age,
                        "changed":[i for i,(a,b) in enumerate(zip(base,cmd)) if a!=b]}
        return cmd
