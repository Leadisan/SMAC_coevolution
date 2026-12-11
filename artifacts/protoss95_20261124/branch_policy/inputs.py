from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import math
HERE=Path(__file__).resolve().parent;H=HERE.parent
spec=spec_from_file_location('branch_physical_inputs',H/'preference/features.py');ff=module_from_spec(spec);spec.loader.exec_module(ff)
def extra(us,vs,old,new):
    row={'allies':us,'visible_enemies':vs};a=ff.features(row,old);b=ff.features(row,new);delta=[n-o for o,n in zip(a,b)]
    # Retain original per-kind order and add explicit geometry for actors whose order differs.
    diffs=[(k,u) for k,u in us.items() if old[int(k[1:])]!=new[int(k[1:])]]
    groups=[]
    for token in (73,74,4):
        these=[(k,u) for k,u in diffs if u[0]==token]
        near=[];pressure=[];follow=[];ready=[]
        for k,u in these:
            nearest=min((math.dist(u[1],w[1]) for a,w in us.items() if a!=k),default=16.)
            near.append(min(2.,nearest/8.))
            pressure.append(sum(math.dist(v[1],u[1])<=ff.reach(v,u)+.05 for v in vs.values())/3)
            follow.append((u[2]+u[3])/ff.STATS[u[0]][0]);ready.append(max(0.,1.-u[4]/25.))
        groups.extend([len(these)/3]+[sum(x)/max(1,len(x)) for x in (near,pressure,follow,ready)])
    return delta[:53]+groups
