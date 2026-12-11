"""Fit sparse changes to the strong direction choice from observed alternative outcomes."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE))
from train import BASE_SHA,SEEDS,STUDY,digest,held,load_cases,read,save,summarize,training_files
from reachable_pair import design as pair_features
from summary import summarize_relative
from reachable_pair import NAMES, extract as extended_extract

BASIC=['static_margin','dynamic_margin_ready','dynamic_in_range','static_in_range','ally_clearance',
       'nearest_support','enemy_clearance','projected_coverage','dynamic_coverage','dynamic_pressure','worst_enemy_margin']
CONTACT=['forward_ally_gap','forward_enemy_gap','front_ally_free_fraction','front_enemy_free_fraction',
         'forward_dynamic_ally_gap','forward_dynamic_enemy_gap','my_previous_motion_alignment','current_owner_speed',
         'previous_order_alignment','previous_order_known','previous_same_native_direction','previous_move','previous_attack']
CONTEXT=['damage_ratio','remaining_cooldown','origin_coverage']
GEOMETRY=['current_range_margin','static_margin','dynamic_margin_ready','origin_coverage','projected_coverage']

def openz(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def snap(expansion_limit):
    base=training_files(144)
    d=STUDY/'data/expansion'
    episodes=read(d/'manifest.json')['episodes'][:expansion_limit]
    assert len(episodes)==expansion_limit
    for ep in episodes:
        p=d/'shards'/f"{ep['sc2_seed']}.json.gz"
        base[str(p.relative_to(STUDY))]=digest(p)
    return base

def auxiliary(case_files):
    sampling={}; distance={}
    for p in case_files:
        game=openz(STUDY/p)
        for o in game['opportunities']:
            key=(game['seed'],o['step'])
            assert key not in sampling
            sampling[key]=1/float(o.get('selection_probability',1.))
            for a,b in o['branches'].items():
                dist=b.get('physical_distance')
                maximum=b.get('nominal_step_distance',b.get('speed_capped_step'))
                if dist is not None and maximum and float(maximum)>0:
                    distance[(*key,int(a))]=min(1.,max(0.,float(dist)/float(maximum)))
    return sampling,distance

def regress(X,Y,W,penalty):
    scale=np.maximum(np.sqrt(np.average(X*X,axis=0,weights=W)),.06)
    z=X/scale
    weighted=z*W[:,None]
    system=z.T@weighted+np.eye(z.shape[1])*penalty
    return np.linalg.solve(system,weighted.T@Y).T,scale

def geometry_head(cases,sw,bag,distances):
    A=[];b=[];w=[]
    ix=[NAMES.index(n) for n in CONTACT]
    for c in cases:
        group=c['scene'],c['step']
        for a,feat in c['features'].items():
            if (*group,a) not in distances:continue
            A.append([1.,*[feat[k] for k in ix]]);b.append(distances[(*group,a)])
            w.append(sw[group]*bag[c['scene']]/len(c['features']))
    assert len(A)>50,'insufficient measured training displacements'
    A=np.asarray(A); b=np.asarray(b);w=np.asarray(w)
    # A fractional logistic model, fitted to observed projected travel fractions.
    theta=np.zeros(A.shape[1]);ridge=np.eye(len(theta))*1.5;ridge[0,0]=.02
    for _ in range(20):
        p=1./(1.+np.exp(-np.clip(A@theta,-30,30)))
        grad=A.T@(w*(p-b))+ridge@theta
        hess=A.T@((w*p*(1-p))[:,None]*A)+ridge
        change=np.linalg.solve(hess,grad);theta-=change
        if np.linalg.norm(change)<1e-7:break
    return dict(indices=ix,v=theta[1:].tolist(),bias=float(theta[0]),geometry_indices=[NAMES.index(n) for n in GEOMETRY],fitted_rows=len(A),native_targets='actual displacement / speed-capped predicted step; clip to [0,1]')

def fit(cases,sampling,distance,seed,arm,contract):
    rng=np.random.default_rng(seed)
    group_ids=sorted({c['scene'] for c in cases})
    bag=dict(zip(group_ids,rng.gamma(4.,.25,len(group_ids))))
    keys=BASIC
    if contract['feature_set']=='clearance_pressure':
        keys=[k for k in BASIC if k not in ('dynamic_margin_ready','dynamic_in_range')]+['static_pressure','target_to_owner_margin']
    ix=[NAMES.index(n) for n in keys];ctx=[NAMES.index(n) for n in CONTEXT]
    t=dict(indices=ix,context=ctx)
    if contract['feature_set']=='contact_clearance':
        t['indices'] += [NAMES.index(k) for k in ('forward_ally_gap','forward_enemy_gap','front_ally_free_fraction','front_enemy_free_fraction','cover_third','cover_twothirds')]
        t['contact']=geometry_head(cases,sampling,bag,distance)
    xs=[];ys=[];weights=[]
    counts=Counter()
    for state in cases:
        moves=sorted(state['features'])
        base=state['strong'];pos=moves.index(base)
        X=np.asarray([state['features'][a] for a in moves])
        transformed=pair_features(X,pos,t)
        old=np.asarray(state['outcomes'][base]);key=state['scene'],state['step']
        for i,a in enumerate(moves):
            if a==base:continue
            y=np.asarray(state['outcomes'][a]); fix=y[0]>old[0];reg=y[0]<old[0]
            counts.update(rows=1,fix=bool(fix),regression=bool(reg))
            # A detector of flips, not raw J regression over highly correlated arms.
            # The guided learner penalizes gradients on damaging false switches.
            target=[float(fix),float(reg),y[2]-old[2],y[3]-old[3],y[4]-old[4]]
            xs.append(transformed[i]);ys.append(target)
            weights.append(sampling[key]*bag[key[0]]/(len(moves)-1)*(contract['regression_cost'] if arm=='revised' and reg else 1.))
    params,scale=regress(np.asarray(xs),np.asarray(ys),np.asarray(weights),32.)
    t.update(weight=params.tolist(),scale=scale.tolist())
    d=dict(arm=arm,regression_cost=contract['regression_cost'] if arm=='revised' else 1.,
           safety_cost=.6 if arm=='revised' else 0.,cover_weight=.30 if arm=='revised' else 0.,
           coverage_tolerance=.10,loss_tolerance=.035,death_tolerance=.03,switch_margin=contract['switch_margin'])
    return dict(kind='stalker_direction_reference_pair',base_sha256=BASE_SHA,features=list(NAMES),pair_model=t,decision=d),counts

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--round',required=True,type=int);ap.add_argument('--contract',type=Path,required=True);ap.add_argument('--expand',type=int,required=True)
    args=ap.parse_args()
    contract=read(args.contract);assert contract['decision']=='train' and contract['feature_set'] in ('clearance_motion','clearance_pressure','contact_clearance')
    assert contract['regression_cost'] in (1.,1.5,2.) and contract['switch_margin'] in (.02,.04,.06)
    path=HERE/f'round_{args.round:03d}'; groups=snap(args.expand);cases=load_cases(groups);sw,distance=auxiliary(groups)
    distance_hash={}
    for name in groups:
        sample=STUDY/name
        side=sample.parent.parent/'distance_shards'/sample.name
        if not side.exists():
            continue
        src=openz(side)
        assert src['source']==groups[name]
        distance_hash[str(side.relative_to(STUDY))]=digest(side)
        for key,entry in src['samples'].items():
            if entry['physical_distance'] is not None:
                distance[tuple(map(int,key.split(':')))]=min(1.,max(0.,entry['physical_distance']/entry['nominal_step_distance']))
    mapped={(s['scene'],s['step']):s for s in cases}
    for name in groups:
        game=openz(STUDY/name)
        for o in game['opportunities']:
            mapped[(game['seed'],o['step'])]['features']=extended_extract(o['payload'],o['owner'],o['target'],o['lower'],o['inputs'],o['prev_public'])
    train=[s for s in cases if not held(s['scene'])]; dev=[s for s in cases if held(s['scene'])]
    assert all(sw[(s['scene'],s['step'])]==1. for s in dev)
    save(path/'freeze.json',dict(data_sha256=groups,contract_sha256=digest(args.contract),seed_split='scene-split-v1,20% heldout',
          train_scene_ids=sorted({r['scene'] for r in train}),validation_scene_ids=sorted({r['scene'] for r in dev}),train_cases=len(train),validation_cases=len(dev),
          diagnostics='Sparse reference-relative weighted ridge. Five heads predict corrections, regressions, and actual/health-loss/death changes; posterior penalty 32, gamma(4,.25) scene bag weight per seed. Extra penalty for changed-correct. Optional fractional logistic supervised contact travel.',seed=SEEDS,sources={str(f.relative_to(STUDY)):digest(f) for f in (Path(__file__),HERE/'features.py',HERE/'direction_score.py',HERE/'direction_runtime.py',HERE/'direction_pair_runtime.py',HERE/'reachable_pair.py',HERE/'contact_features.py',HERE/'train.py')},displacement_targets=len(distance),displacement_sources=distance_hash))
    (path/'runtime_module.txt').write_text('direction_pair_runtime\n')
    res={}
    for arm in ('control','revised'):
        for seed in SEEDS:
            out=path/arm/f'seed-{seed}'
            p,counts=fit(train,sw,distance,seed,arm,contract)
            save(out/'policy.json',p);card,details=summarize_relative(dev,p);save(out/'validation_choices.json',details)
            res[f'{arm}_{seed}']=dict(checkpoint_sha256=digest(out/'policy.json'),training_counts=counts,validation=card)
    save(path/'training_audit.json',dict(status='complete',method='reference_pair',preparation=digest(path/'freeze.json'),models=res))
    print({k: (v['validation']['changed'],v['validation']['fixes'],v['validation']['regressions']) for k,v in res.items()})

if __name__=='__main__':main()
