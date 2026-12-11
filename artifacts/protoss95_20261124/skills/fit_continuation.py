"""Fit persistence of the incumbent's per-unit command after one or two game decisions."""
import gzip,json,math
from pathlib import Path
import numpy as np
from fit_movement import tree
from movement_estimate import predict
HERE=Path(__file__).resolve().parent
ARC=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games';NEW=HERE.parent/'trials/games'
KINDS={73:1,74:2,4:3};RANGE={73:.1,74:6.,4:7.};R={73:.5,74:.625,4:1.};AXIS={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
FEATURES=['kind','order_class','ahead_beats','own_cd','enemy_count','friends','in_range','risk','old_target_margin','nearest_foe_gap','friend_dist','along_team','along_enemy','hp_fraction']
def gap(a,b):
    return math.dist(a[1],b[1])-RANGE[a[0]]-R[a[0]]-R[b[0]]
def features(z,actor,order,t):
    own=z['allies'];enemies=z['visible_enemies'];u=own[actor];p=u[1];kind=u[0]
    partners=[v for b,v in own.items() if b!=actor and v[2]>0]
    risks=[gap(v,u) for v in enemies.values()];gaps=[gap(u,v) for v in enemies.values()]
    nearest=min(enemies.values(),key=lambda w:math.dist(p,w[1])) if enemies else None
    target=enemies.get(f'e{order-6}') if order>=6 else None
    axis=AXIS.get(order,(0.,0.))
    def component(q):return (q[0]-p[0])*axis[0]+(q[1]-p[1])*axis[1]
    return [KINDS[kind],0 if order==1 else 1 if order<6 else 2,t,u[4],len(enemies),len(partners),
            sum(x<=.02 for x in gaps),sum(x<=.02 for x in risks),min(gap(u,target),16) if target else 18.,
            min([18.,*gaps]),min([20.,*(math.dist(p,v[1]) for v in partners)]),
            sum(component(v[1]) for v in partners)/max(1,len(partners)),component(nearest[1]) if nearest else 0.,
            sum(u[2:4])/{4:350.,73:150.,74:160.}[kind]]
def data(root,stages):
    x=[];y=[]
    for s in stages:
        for path in sorted((root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
            with gzip.open(path,'rt') as f:frames=list(map(json.loads,f))
            for i,f in enumerate(frames[:-2]):
                if not f['visible_enemies']:continue
                for dt in (1,2):
                    aft=frames[i+dt]
                    for a,u in f['allies'].items():
                        j=int(a[1:]);order=f['actions'][j]
                        if order<1 or a not in aft['allies'] or aft['allies'][a][2]<=0:continue
                        if order>=6 and f'e{order-6}' not in aft['visible_enemies']:continue
                        x.append(features(aft,a,order,dt));y.append(int(aft['actions'][j]==order))
    return np.array(x),np.array(y,float)
def emit(node):
    if 'mean' in node:return f'{node["mean"][0]:.5f}'
    return f'(f[{node["feature"]}]<={node["threshold"]:.9f}?{emit(node["left"])}:{emit(node["right"])})'
def main():
    x,y=data(ARC,['learn','dev']);test,labs=data(NEW,['train1','train2','train3'])
    tr=tree(x,y[:,None]);pred=np.array([predict(tr,v)[0] for v in test]);label=y.mean();const=np.zeros_like(labs)+label
    def metrics(mask):
        p,l=pred[mask],labs[mask];keep=p>=.68
        return dict(n=len(l),repeat=float(l.mean()),model_brier=float(np.mean((p-l)**2)),constant_brier=float(np.mean((const[mask]-l)**2)),covered=int(keep.sum()),accuracy_selected=float(l[keep].mean()) if any(keep) else None)
    report={'train_rows':len(y),'learn_scenarios':192,'validation_scenarios':72,'validation':{'all':metrics(np.ones(len(labs),bool)),**{k:metrics(test[:,1]==i) for i,k in enumerate(['stop','move','attack'])}}}
    (HERE/'continuation.json').write_text(json.dumps({'input':FEATURES,'classifier':tr,'metrics':report},indent=2))
    (HERE/'continuation.inc').write_text('static double learned_continuation(const double* f){return '+emit(tr)+';}\n')
    print(report)
if __name__=='__main__':main()
