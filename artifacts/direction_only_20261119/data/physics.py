"""Compare public action-endpoint forecasts against the same development-only observed counts."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/phase_return_20261118/routes'))
from route_metric import prior


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def held(seed):
    return int(hashlib.sha256(f'scene-split-v1-{seed}'.encode()).hexdigest()[:12],16)%5==0

def shifted(state,previous):
    visible={}
    for e,x in state['visible_enemies'].items():
        p=(previous or {}).get('visible_enemies',{}).get(e)
        known=p is not None and p['tag']==x['tag'] and previous['game_loop']+state['step_mul']==state['game_loop']
        offset=[a-b for a,b in zip(x['position'],p['position'])] if known else [0.,0.]
        visible[e]={**x,'position':[a+b for a,b in zip(x['position'],offset)]}
    return {**state,'visible_enemies':visible}

def metrics(rows):
    ret={}; n=len(rows)
    for k in ('command_static','speed_static','speed_enemy_velocity'):
        outcomes=[[abs(z[k]-z['obs']), int(z[k]==z['obs']), int((z[k]<z['stand'])==z['lower'])] for z in rows]
        groups=defaultdict(list)
        for r,e in zip(rows,outcomes):groups[r['seed']].append(e)
        scene_mean=np.asarray([np.mean(v,axis=0) for v in groups.values()]); avg=np.mean(outcomes,axis=0)
        ret[k]=dict(n=n,scenes=len(groups),mean_abs_count_error=avg[0],exact_count=sum(int(x[1]) for x in outcomes),correct_lower=sum(int(x[2]) for x in outcomes),
           scene_equal_weight_mae=float(scene_mean[:,0].mean()),scene_equal_weight_exact=float(scene_mean[:,1].mean()),scene_equal_weight_correct_lower=float(scene_mean[:,2].mean()))
    return ret

def differences(rows):
    seeds=sorted({z['seed'] for z in rows});rng=np.random.default_rng(119339);draw=rng.integers(0,len(seeds),(10000,len(seeds)))
    score=[]
    for s in seeds:
        data=[z for z in rows if z['seed']==s]
        score.append([len(data),sum(abs(z['speed_enemy_velocity']-z['obs'])-abs(z['speed_static']-z['obs']) for z in data),
                     sum(int((z['speed_enemy_velocity']<z['stand'])==z['lower'])-int((z['speed_static']<z['stand'])==z['lower']) for z in data)])
    a=np.asarray(score,float); total=a.sum(0);r=a[draw].sum(1)
    return {k:dict(diff=total[i]/total[0],ci95=np.quantile(r[:,i]/r[:,0],[.025,.975]).tolist()) for i,k in [(1,'mae'),(2,'correct_lower_rate')]}

def assess():
    files=sorted((HERE/'shards').glob('*.gz'));assert len(files)==152
    rows=[];displacement=[];n=0
    for f in files:
        episode=read(f);ref={}
        for w in episode['opportunities']:
            state=w['payload']['state']; aid=f"u{w['owner']}"; move_state=shifted(state,w['prev_public']); orig=state['allies'][aid]['position']
            strong_joint=w['branches'][str(w['strong'])]['joint']
            for a,z in w['branches'].items():
                n+=1;folder=z['evidence']
                if folder not in ref:ref[folder]=read(HERE/folder/'trajectory.json.gz')
                raw=ref[folder][w['step']-1]['route'];dist=raw['displacement']
                if dist is not None:displacement.append((float(dist),episode['seed']))
                if not z['known']:continue
                assert raw['same_visible_roster'] and raw['same_roster_observed_lower'] is not None and dist is not None
                command=state['movement_candidates'][aid][a]['destination'];cap=prior.predicted_move(state,aid,int(a))['destination']
                assert math.isclose(math.dist(orig,command),2.,abs_tol=.0011) and math.isclose(math.dist(orig,cap),1.4765625,abs_tol=.0011)
                vals=[prior.projected_count(s,aid,p) for s,p in ((state,command),(state,cap),(move_state,cap))]
                assert vals[1]==w['inputs']['projected'][a] and all(isinstance(v,int) for v in vals)
                rows.append(dict(seed=episode['seed'],held=held(episode['seed']),is_strong=(int(a)==w['strong']),strong_joint=strong_joint,short=dist<1,step=w['step'],action=int(a),
                             command_static=vals[0],speed_static=vals[1],speed_enemy_velocity=vals[2],obs=z['observed_coverage'],stand=z['standing_coverage'],lower=raw['same_roster_observed_lower']))
    groups={'all':rows,'scene_train':[r for r in rows if not r['held']],'scene_validation':[r for r in rows if r['held']],
            'distance_under_one':[r for r in rows if r['short']],'distance_one_or_more':[r for r in rows if not r['short']],
            'baseline_joint_success_all_directions':[r for r in rows if r['strong_joint']], 'baseline_no_joint_all_directions':[r for r in rows if not r['strong_joint']],
            'strong_action_joint_success':[r for r in rows if r['is_strong'] and r['strong_joint']], 'strong_action_no_joint':[r for r in rows if r['is_strong'] and not r['strong_joint']],
            **{f'direction_{a}':[r for r in rows if r['action']==a] for a in range(2,6)}}
    dist=np.asarray([d for d,s in displacement]);out=dict(coverage_scope='All paired strong and alternative legally improving moves on the same fixed development windows. Unknown terminal/mismatched enemy rosters excluded for every forecast. Physics checks post hoc; displacement under one is observed outcome, not an input; can reflect command history or congestion. Enemy extrapolation uses visible tags from one previous decision, defaults to zero when unavailable.',n_labels=n,comparable_count=len(rows),displacements=len(dist),under_one=int((dist<1).sum()),median_displacement=float(np.median(dist)),
                 n_displacements_over_1_8=int((dist>=1.8).sum()),metrics={k:metrics(v) for k,v in groups.items() if v},paired_dynamic_minus_current={k:differences(v) for k,v in groups.items() if v})
    with (HERE/'physics.json').open('x') as file:json.dump(out,file,indent=2);file.write('\n')
    print(n,len(rows),np.median(dist),out['under_one'],out['metrics']['all'],out['paired_dynamic_minus_current']['all'])

if __name__=='__main__':assess()
