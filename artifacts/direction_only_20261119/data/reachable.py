"""Observed-distance calibration as an independent development test of the congestion hypothesis."""
import json
import math
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from short_steps import HERE, held, read, record, sub, alignment
sys.path.insert(0,str(HERE.parents[2]/'artifacts/phase_return_20261118/routes'))
from route_metric import prior


def advanced(w,a,s):
    state=w['payload']['state']; aid=f"u{w['owner']}";actor=state['allies'][aid];origin=actor['position'];end=prior.predicted_move(state,aid,int(a))['destination'];vv=sub(end,origin);length=math.hypot(*vv);v=[x/length for x in vv]
    def evidence(pool,prev):
        rows=[]
        for tag,u in pool.items():
            if tag==aid or not u['alive'] or u['is_flying']!=actor['is_flying']:continue
            offset=sub(u['position'],origin);along=float(np.dot(offset,v));side=abs(offset[0]*v[1]-offset[1]*v[0]);rad=actor['radius']+u['radius']
            if along<=0 or side>rad:continue
            entry=max(0.,along-math.sqrt(max(0.,rad**2-side**2)));old=prev.get(tag);known=old and old['tag']==u['tag']; motion=sub(u['position'],old['position']) if known else [0.,0.]
            rows.append((entry,side,along,float(np.dot(motion,v)),math.hypot(*motion)))
        return min(rows,default=(4.,4.,4.,0.,0.))
    prev=w['prev_public'] or {};own=evidence(state['allies'],prev.get('allies',{}));enemy=evidence(state['visible_enemies'],prev.get('visible_enemies',{}));
    return [s['ally_gap'],s['enemy_gap'],*own,*enemy,s['cd'],s['vel'],s['align'],s['order_align'],s['prev_move']]

def main():
    side=read(HERE/'step_distance.json.gz')['samples'];rows=[]
    for f in sorted((HERE/'shards').glob('*.gz')):
        for w in read(f)['opportunities']:
            for a,x in w['branches'].items():
                d=side[f"{w['seed']}:{w['step']}:{a}"]['physical_distance']
                if d is None:continue
                r=record(w,a,d);r.update(features=advanced(w,a,r),w=w,out=x);rows.append(r)
    train=[r for r in rows if not r['held']];test=[r for r in rows if r['held']]; X=lambda rr:[r['features'] for r in rr]
    # Fit on different complete game seeds from the comparison, fixed learning limits.
    learner=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=14,l2_regularization=2,learning_rate=.06,random_state=200)
    learner.fit(X(train),[r['distance'] for r in train]); dist=np.clip(learner.predict(X(test)),0.,1.4765625); kk=Counter();errors=[]
    for r,d in zip(test,dist):
        w=r['w'];aid=f"u{w['owner']}";s=w['payload']['state'];o=s['allies'][aid]['position'];full=prior.predicted_move(s,aid,r['action'])['destination'];l=math.dist(full,o);p=[x+d*(y-x)/l for x,y in zip(o,full)];z=r['out'];static=w['inputs']['projected'][str(r['action'])];projected=prior.projected_count(s,aid,p)
        kk['n']+=1;kk['full_distance_abs_error']+=abs(r['distance']-l);kk['model_distance_abs_error']+=abs(r['distance']-d)
        if z['known']:
            obs=z['observed_coverage'];standing=z['standing_coverage'];kk['known']+=1;kk['base_count_error']+=abs(static-obs);kk['model_count_error']+=abs(projected-obs);kk['base_right_drop']+=int((static<standing)==z['actual']);kk['model_right_drop']+=int((projected<standing)==z['actual']);
            errors.append((r['seed'],abs(projected-obs)-abs(static-obs),int((projected<standing)==z['actual'])-int((static<standing)==z['actual'])))
    g=np.asarray([(len(e),sum(z[1] for z in e),sum(z[2] for z in e)) for s in sorted({r[0] for r in errors}) for e in [[r for r in errors if r[0]==s]]]); rng=np.random.default_rng(4195);draw=rng.integers(0,len(g),(12000,len(g)));t=g[draw].sum(1);diff=t[:,1:]/t[:,[0]]
    out={'scope':'Physics-only diagnostic. All tested trajectories are development held by seed; one-step length estimated by a fixed small gradient tree using only prior/current visible geometry/orders, then substitute learned distance in current static-coverage geometry. No candidate policy is deployed here.', 'fit_n':len(train),'validation_n':len(test),'points':dict(kk),'cluster95_diff_count_mae_then_correct_lower':np.quantile(diff,[.025,.975],axis=0).T.tolist()}
    with (HERE/'reachable.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(dict(kk),out['cluster95_diff_count_mae_then_correct_lower'])

if __name__=='__main__':main()
