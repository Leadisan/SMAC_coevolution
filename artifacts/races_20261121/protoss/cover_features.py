"""Observed pre-handoff opportunity for a persisted front/partner assignment."""
import math
from handoff_features import geometry,RADIUS,RANGE

def features(row,prior,a,old,new):
    f=geometry(row,a,old,new);u=row['allies'][a];p=u[1];t=u[0];foes=row['visible_enemies'];partners=row['allies'];hp=lambda v:v[2]+v[3]
    before=prior.get(a,u);recent=max(0.,hp(before)-hp(u));threats=[e for e,v in foes.items() if math.dist(v[1],p)<RANGE[v[0]]+RADIUS[t]+RADIUS[v[0]]+1.8]
    support=max((sum(row['masks'][int(b[1:])][6+int(e[1:])] for b in partners if b!=a) for e in threats),default=0)
    return dict(f,front_ranged=float(t!=73),front_giant=float(t==4),health_fraction=hp(u)/{4:350,73:150,74:160}[t],recent_loss=recent,threats=len(threats),available_support=support,edge_distance=min(p[0],32.-p[0],p[1],32.-p[1]),nearest_ally=min((math.dist(p,v[1]) for b,v in partners.items() if b!=a),default=99.),giants=sum(v[0]==4 for v in partners.values()))
