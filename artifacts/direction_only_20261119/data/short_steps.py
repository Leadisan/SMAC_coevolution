"""Is sub-unit displacement predictable strictly from the public frame before moving?"""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'learning'))
from features import gap_to_path, predicted_move

def read(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def held(seed):
    return int(hashlib.sha256(f'scene-split-v1-{seed}'.encode()).hexdigest()[:12],16)%5==0

def alignment(direction,vector):
    n=math.hypot(*vector);return sum(a*b for a,b in zip(direction,vector))/n if n>.01 else 0.

def sub(a,b):return [x-y for x,y in zip(a,b)]

def record(w,a,d):
    aid=f"u{w['owner']}";s=w['payload']['state']; actor=s['allies'][aid]; origin=actor['position']; end=predicted_move(s,aid,int(a))['destination']; vector=sub(end,origin);v=[x/math.hypot(*vector) for x in vector]
    def nearest(group):
        gaps=[]
        for key,u in group.items():
            if key==aid or not u['alive'] or u['is_flying']!=actor['is_flying']:continue
            pos=u['position'];dx=sub(pos,origin)
            if np.dot(dx,v)<=0:continue
            gaps.append(gap_to_path(origin,end,pos,actor['radius']+u['radius']))
        return min([4.,*gaps])
    ally_gap=nearest(s['allies']);enemy_gap=nearest(s['visible_enemies']);older=(w['prev_public'] or {}).get('allies',{}).get(aid)
    vel=sub(origin,older['position']) if older and older['tag']==actor['tag'] else [0,0];speed=math.hypot(*vel);align=alignment(v,vel)
    order=next(iter(actor['orders']),{});kind=order.get('kind','none'); dest=order.get('target_position'); tag=order.get('target_unit')
    if dest is None and tag:
        target=s['visible_enemies'].get(tag) or s['allies'].get(tag); dest=target.get('position') if target else None
    order_align=alignment(v,sub(dest,origin)) if dest is not None else 0.
    prior=int(s['previous_action_ids'].get(aid,-1));cd=actor['weapon_cooldown_loops'];t=w['step'];
    return dict(seed=w['seed'],step=t,action=int(a),held=held(w['seed']),short=int(d<1),distance=d, ally_gap=ally_gap,enemy_gap=enemy_gap,vel=speed,align=align,order=kind,
             has_order=int(kind!='none'),order_target=int(dest is not None),order_align=order_align,prev_move=int(2<=prior<=5),prev_attack=int(prior>=6),prev_same=int(prior==int(a)),
             order_move=int(kind=='move'),order_attack=int(kind=='attack'),cd=cd,health=w['branches'][a]['hp0'],n_lower=len(w['lower']))

def counts(rows):
    c=sum(r['short'] for r in rows);return dict(n=len(rows),scenes=len({r['seed'] for r in rows}),short=c,rate=c/len(rows) if rows else None)

def train(data,features):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train=[r for r in data if not r['held']]; test=[r for r in data if r['held']]; cols=list(features)
    x=lambda rows: np.asarray([[r[k] for k in cols] for r in rows]); y=lambda rows: np.asarray([r['short'] for r in rows]);
    model=make_pipeline(StandardScaler(), LogisticRegression(C=.25,solver='lbfgs',max_iter=400,random_state=100)); model.fit(x(train),y(train));pred=model.predict_proba(x(test))[:,1];truth=y(test)
    gs={s:[i for i,r in enumerate(test) if r['seed']==s] for s in sorted({r['seed'] for r in test})}; ids=list(gs);rng=np.random.default_rng(10357)
    def vals(idx):
        t=truth[idx];p=pred[idx]
        return [roc_auc_score(t,p),average_precision_score(t,p)]
    sampled=[]
    for _ in range(1000):
        idx=np.concatenate([gs[s] for s in rng.choice(ids,len(ids))]);
        if len(np.unique(truth[idx]))==2:sampled.append(vals(idx))
    baserate=y(train).mean(); raw={k:v for k,v in zip(['auc','average_precision'],vals(np.arange(len(test))))}
    return dict(**raw,features=cols,theme='logistic, fixed C=.25, no threshold tuning',ci95_by_scene=np.quantile(sampled,[.025,.975],axis=0).T.tolist(),
       brier=brier_score_loss(truth,pred),constant_brier=brier_score_loss(truth,np.repeat(baserate,len(test))),n_training=len(train),n_validation=len(test),validation_prevalence=truth.mean())

def main():
    side=read(HERE/'step_distance.json.gz')['samples']; rows=[]
    for f in sorted((HERE/'shards').glob('*.gz')):
        for w in read(f)['opportunities']:
            for a in w['branches']:
                d=side[f"{w['seed']}:{w['step']}:{a}"]['physical_distance']
                if d is not None:rows.append(record(w,a,d))
    subsets={'all':lambda r:True,'ally_path_overlap':lambda r:r['ally_gap']<=0,'ally_path_clear':lambda r:r['ally_gap']>0,'enemy_path_overlap':lambda r:r['enemy_gap']<=0,'enemy_path_clear':lambda r:r['enemy_gap']>0,
             'no_path_overlap':lambda r:min(r['enemy_gap'],r['ally_gap'])>0,'some_path_overlap':lambda r:min(r['enemy_gap'],r['ally_gap'])<=0,
             'previous_still':lambda r:r['vel']<.10,'previous_moving_same_half':lambda r:r['vel']>=.1 and r['align']>.5,'previous_moving_opposite_half':lambda r:r['vel']>=.1 and r['align']<-.5,
             'previous_moving_transverse':lambda r:r['vel']>=.1 and -.5<=r['align']<=.5,'previous_action_attack':lambda r:r['prev_attack'],'previous_action_move':lambda r:r['prev_move'],
             'current_order_attack':lambda r:r['order_attack'],'current_order_move':lambda r:r['order_move'],'no_order':lambda r:not r['has_order'],
             'cooldown_8to12':lambda r:r['cd']<=12,'cooldown_12to18':lambda r:12<r['cd']<=18,'cooldown_gt18':lambda r:r['cd']>18}
    rates={split:{k:counts([r for r in rows if (split=='all' or r['held']==(split=='validation')) and fn(r)]) for k,fn in subsets.items()} for split in ('all','training','validation')}
    geo=['ally_gap','enemy_gap']; vel=['vel','align']; order=['has_order','order_target','order_align','order_move','order_attack','prev_move','prev_attack','prev_same','cd'];models={
       name:train(rows,cols) for name,cols in [('geometry',geo),('previous_velocity',vel),('orders_and_cooldown',order),('geometry_velocity',geo+vel),('all_public',geo+vel+order)]}
    out=dict(scope='Training/development only: split by frozen SHA256 seed groups. Short is physically observed displacement below 1 world unit; all observed displacements eligible even when enemy roster changes. Death with no position excluded. No SC2 facing field is published. Previous-motion and order angles are substitutes, not measured facing.', rates=rates,models=models,
      joint_order_counts=Counter(r['order'] for r in rows),sidecar_sha256=hashlib.sha256((HERE/'step_distance.json.gz').read_bytes()).hexdigest())
    with (HERE/'short_steps.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print({k:(r['auc'],r['average_precision'],r['validation_prevalence']) for k,r in models.items()});print(rates['validation'])

if __name__=='__main__':main()
