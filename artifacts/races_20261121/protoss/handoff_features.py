"""The same public first-divergence inputs in training traces and live SMAC."""
import math
RADIUS={4:1.,73:.5,74:.625};RANGE={4:7.,73:.1,74:6.};DELTA={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def geometry(row,a,old,new):
    u=row['allies'][a];p=u[1];foes=row['visible_enemies'];allies=row['allies'];i=int(a[1:]);d=math.dist
    def endpoint(m):return tuple(p[j]+1.477*DELTA.get(m,(0,0))[j] for j in (0,1))
    def gap(x):return min((d(x,v[1])-RANGE[u[0]]-RADIUS[u[0]]-RADIUS[v[0]] for v in foes.values()),default=99.)
    def clearance(x):return min((d(x,b[1])-RADIUS[b[0]]-RADIUS[u[0]] for k,b in allies.items() if k!=a),default=99.)
    enemy=min(foes,key=lambda e:d(p,foes[e][1])) if foes else None
    support=sum(bool(row['masks'][int(k[1:])][6+int(enemy[1:])]) for k in allies if k!=a) if enemy else 0
    return dict(step=row['step'],members=len(allies),visible=len(foes),own_cd=u[4],hp=u[2]+u[3],gap=gap(p),formation_gap=max((d(p,b[1]) for b in allies.values()),default=0.),direct_improvement=gap(endpoint(old))-gap(endpoint(new)),clearance_improvement=clearance(endpoint(new))-clearance(endpoint(old)),partner_support=support,original_move=float(old in DELTA),available_shot=float(any(row['masks'][i][6:])))

def accept(model,features):
    if isinstance(model,bool):return model
    return (features[model['feature']]<=model['threshold'])==model['le']
