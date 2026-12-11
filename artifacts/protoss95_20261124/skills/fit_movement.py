"""Fit a shallow multi-output tree to observed forward/lateral displacement in SC2."""
import gzip,json
from pathlib import Path
import numpy as np
from movement_estimate import DIRS,SPEED,FEATURES,features,observe,predict
HERE=Path(__file__).resolve().parent
DEV=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games';NEW=HERE.parent/'trials/games'
def rows(root,stages):
    x=[];y=[]
    for stage in stages:
        for path in sorted((root/stage/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
            with gzip.open(path,'rt') as f:frames=list(map(json.loads,f))
            pos=[observe(f) for f in frames]
            for k,(now,then) in enumerate(zip(pos,pos[1:])):
                old=pos[k-1] if k else now
                last={f'u{i}':a for i,a in enumerate(frames[k-1]['actions'])} if k else {}
                for j,cmd in enumerate(frames[k]['actions']):
                    a=f'u{j}'
                    if cmd not in DIRS or a not in then or a not in now:continue
                    kind,p=now[a];z=then[a][1];dx,dy=z[0]-p[0],z[1]-p[1];vx,vy=DIRS[cmd]
                    x.append(features(now,old,last,a,cmd))
                    y.append([(dx*vx+dy*vy)/SPEED[kind],(-dx*vy+dy*vx)/SPEED[kind]])
    return np.array(x),np.array(y)
def tree(x,y,depth=0):
    node={'mean':list(np.round(y.mean(0),5)),'n':len(y)}
    if depth==5 or len(y)<90:return node
    best=0.;best_rule=None
    for j in range(x.shape[1]):
        col=x[:,j];levels=np.unique(np.quantile(col,np.arange(1,20)/20))
        if j in (0,6):levels=np.unique(col)
        total=y.sum(0)
        for t in levels[:-1] if j in (0,6) else levels:
            a=col<=t;n=a.sum()
            if min(n,len(a)-n)<40:continue
            u=y[a].sum(0);v=total-u
            gain=float(((u*u)/n+(v*v)/(len(a)-n)-(total*total)/len(a)).sum())
            if gain>best:best=gain;best_rule=(j,float(t),a)
    if best_rule is None or best<.04:return node
    j,t,a=best_rule
    return dict(feature=j,threshold=t,n=len(y),left=tree(x[a],y[a],depth+1),right=tree(x[~a],y[~a],depth+1))
def main():
    x,y=rows(DEV,['learn','dev']);test,actual=rows(NEW,['train1','train2','train3'])
    tr=tree(x,y)
    (HERE/'movement_tree.json').write_text(json.dumps({'trained_openings':192,'features':FEATURES,'tree':tr},indent=2))
    answer=np.array([predict(tr,vec) for vec in test]);nominal=np.zeros_like(actual);nominal[:,0]=1
    blocked=actual[:,0]<.40;called=answer[:,0]<.55
    def eval(mask):
        return dict(n=int(mask.sum()),forward_mae_model=float(np.mean(abs(answer[mask,0]-actual[mask,0]))),forward_mae_fullstep=float(np.mean(abs(nominal[mask,0]-actual[mask,0]))),lateral_mae_model=float(np.mean(abs(answer[mask,1]-actual[mask,1]))),lateral_mae_zero=float(np.mean(abs(actual[mask,1]))))
    metrics={'training_transitions':len(y),'test_openings':72,'all':eval(np.ones(len(actual),bool)),'physical_obstacle':eval(np.min(test[:,[4,5]],axis=1)<.3),'obstruction_prediction':{'true_obstructed':int(blocked.sum()),'predicted':int(called.sum()),'correct':int((called&blocked).sum())}}
    (HERE/'development/movement_metrics.json').write_text(json.dumps(metrics,indent=2));print(metrics)
if __name__=='__main__':main()
