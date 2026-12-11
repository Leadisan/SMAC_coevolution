"""Bind a local pair and a trio during a dispersed long-range Protoss opening."""
import itertools
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import tools,public,hp,idx,dist,reach
import fan

class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant; self.fan=fan.TeamPolicy('fan'); self.groups=None; self.turn=0
    def bind(self,live):
        points={a:v['position'] for a,v in live.items()}
        if sum(u['unit_type_id']==74 for u in live.values())<4 or any(u['unit_type_id']==4 for u in live.values()): return ()
        if max(dist(p,q) for p in points.values() for q in points.values())<=6:return ()
        def diameter(g):return max(dist(points[a],points[b]) for a,b in itertools.combinations(g,2))
        candidates=[]
        for pair in itertools.combinations(live,2):
            trio=tuple(a for a in live if a not in pair)
            candidates.append((diameter(pair)+diameter(trio)+.45*max(diameter(pair),diameter(trio)),pair,trio))
        return min(candidates)[1:]
    def act(self,payload,base_actions):
        s=payload['state']; live=public(s); foes=s['visible_enemies']; orders=self.fan.act(payload,base_actions);self.turn+=1
        self.telemetry={'events':{}}; original=list(orders)
        if self.groups is None:self.groups=self.bind(live)
        if not self.groups or self.turn>26 or len(live)<4:return orders
        if self.fan.base.telemetry['controller']!='muster_contact' or self.fan.base.original.controller.muster.phase=='combat':return orders
        groups=[[a for a in g if a in live] for g in self.groups]
        for pi,group in enumerate(groups):
            other=groups[1-pi];p={a:u['position'] for a,u in live.items()}
            center=lambda g:tuple(sum(p[a][k] for a in g)/len(g) for k in (0,1))
            ally_center=center(group);other_center=center(other); shared=(ally_center[0]*.25+other_center[0]*.75,ally_center[1]*.25+other_center[1]*.75)
            seen=[e for e,v in foes.items() if any(dist(p[a],v['position'])<=10 for a in group)]
            target=min(seen,key=lambda e:(hp(foes[e])+42)*(1+.10*sum(max(0.,dist(p[a],foes[e]['position'])-reach(live[a],foes[e])) for a in group))) if seen else None
            attackers=sum(any(dist(p[a],foes[e]['position'])<=reach(foes[e],live[a])+.8 for a in group) for e in seen)
            for a in group:
                u=live[a];pos=p[a];legal=[e for e in seen if tools.legal_shot(s,a,e)];native=[e for e in seen if s['relations'][a][e]['in_weapon_range']]; cd=u['weapon_cooldown_loops'];act=orders[idx(a)]
                if legal and cd<=8:
                    best=target if target in legal else min(legal,key=lambda e:hp(foes[e]));act=6+idx(best)
                elif native and cd<=8 and self.variant!='pair_push':act=1
                else:
                    if self.variant=='pair_hold' and target and attackers<=len(group) and len(group)>=2:
                        if not legal and dist(pos,foes[target]['position'])<9:point=foes[target]['position']
                        else:point=ally_center
                    elif self.variant=='pair_push' and target and attackers<len(group) and hp(u)>70:point=foes[target]['position']
                    else:point=shared
                    ownrisk=lambda q:sum(max(0,reach(foes[e],u)+.8-dist(q,foes[e]['position'])) for e in seen)
                    def utility(q):return -dist(q,point)-(1.6 if attackers>=len(group) else .15)*ownrisk(q)-.36*max(0.,dist(q,ally_center)-5)
                    opts=[(utility(q),j) for j,q in tools.destinations(s,a)]
                    act=max(opts)[1] if opts and max(opts)[0]>utility(pos)+.05 else 1
                if act!=original[idx(a)]:self.telemetry['events'][a]=[original[idx(a)],act,pi,target,attackers]
                orders[idx(a)]=act
        return orders
