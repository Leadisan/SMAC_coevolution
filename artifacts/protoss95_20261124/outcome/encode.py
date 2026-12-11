"""Invariant state-action features for game-outcome and short-window return predictions."""
from pathlib import Path
import sys,math
S=Path(__file__).resolve().parent.parent/'preference'
sys.path.insert(0,str(S))
from importlib.util import spec_from_file_location,module_from_spec
_s=spec_from_file_location('outcome_game_features',S/'features.py')
base=module_from_spec(_s);_s.loader.exec_module(base)
features,soft,shot,reach,distance,STATS=base.features,base.soft,base.shot,base.reach,base.distance,base.STATS
def context(f):
    us=f['allies'];vs=f['visible_enemies'];z=[]
    for own,others in ((us,vs),(vs,us)):
        for kind in (73,74,4):
            units=[u for u in own.values() if u[0]==kind]
            z += [len(units)/5,sum(u[2]+u[3] for u in units)/350.,max(((u[2]+u[3])/STATS[kind][0] for u in units),default=0.)]
        xs=[]
        for u in own.values():
            nearby=sorted(distance(u[1],w[1]) for w in others.values())
            hits=[soft(distance(u[1],v[1])-reach(u,v)) for v in others.values()]
            threat=sum(soft(distance(u[1],v[1])-reach(v,u))*shot(v,u)/20. for v in others.values())
            support=max((sum(soft(distance(v[1],b[1])-reach(b,v)) for b in own.values() if b is not u)*soft(distance(v[1],u[1])-reach(u,v)) for v in others.values()),default=0.)
            xs.append((min(1.,(nearby[0] if nearby else 32.)/12.),sum(hits)/4,threat/4,support/4,
                       min(1.,threat*18/max(1.,u[2]+u[3])),(u[4] or 0)/30.))
        z+= [max((r[j] for r in xs),default=0.) for j in range(6)]
        z+= [sum(r[j] for r in xs)/max(1,len(xs)) for j in range(6)]
    return z
def representation(f,actions,ctx):
    return ctx+features(f,actions)
