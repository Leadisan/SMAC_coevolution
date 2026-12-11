"""Estimate a firing interval only after a public, isolated, damage-compatible Protoss shot."""
from public import *
def new_evidence(previous,current):
    if previous is None:return {}
    old=previous['allies'];us=current['allies'];past=previous['visible_enemies'];now=current['visible_enemies'];events={}
    for a,u in us.items():
        if a not in old:continue
        dmg=total(old[a])-total(u)
        if dmg<8:continue
        possible=[]
        for e,v in past.items():
            if gap(v,old[a])>1.6 and (e not in now or gap(now[e],u)>.4):continue
            if v[0]==4:possible.append((e,False));continue
            raw=damage(v,old[a]);valid=abs(dmg-raw)<=1.05
            possible.append((e,valid))
        if len(possible)==1 and possible[0][1] and possible[0][0] in now:events[possible[0][0]]=a
    return events
