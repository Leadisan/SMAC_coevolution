"""Pure behavior descriptors and group-held-out, NumPy-only routing diagnostics.

Outcome labels enter only cross_validated_router, never behavior_descriptor.
Routing features must be captured at the decision entry frame, before choosing
the candidate; the CLI requires this provenance explicitly. Oracle is a posthoc
union upper bound, not an executable selector or a claim about skill composition.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from rl_v4.paths import output_path
    from rl_v4.public_geometry import public_relative_features
else:
    from .paths import output_path
    from .public_geometry import public_relative_features

BEHAVIOR_KEYS = ('contact_spread','combat_move_rate','attack_concentration')


def public_router_features(ep,entry_step):
    """Capture features before the first candidate-controlled action.

    Accept a single feature frame (entry_step is its absolute episode index) or
    an unbatched episode (slice at entry_step). This projection has no outcome,
    chosen action, base label, latent, hidden state or post-entry fields. The
    public-state digest uses the actual full pre-action inputs, not just a pooled
    vector; a collector must ALSO store its prior executed-prefix digest.
    """
    if type(entry_step) is not int or entry_step<0:raise ValueError('invalid entry step')
    alive=np.asarray(ep['alive'])
    fields=('allies','enemies','summary','global','legal','alive','enemy_mask','reset','valid',
            'prev_exec_action','self_geometry','ally_edges','enemy_edges')
    if alive.ndim==1:
        frame={key:np.asarray(ep[key]) for key in fields if key in ep}
    elif alive.ndim==2 and entry_step<len(alive):
        frame={key:np.asarray(ep[key])[entry_step] for key in fields if key in ep}
    else:raise ValueError('invalid entry frame shape or index')
    if not bool(np.asarray(frame.get('valid',True))):raise ValueError('entry frame cannot be padding')
    vector=public_relative_features(frame)
    canonical=json.dumps({key:value.tolist() for key,value in sorted(frame.items())},
                         sort_keys=True,separators=(',',':'),allow_nan=False)
    return dict(decision_entry_public=vector.tolist(),entry_step=entry_step,
                entry_public_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                feature_provenance='decision_entry_public')


def opening_groups(identities):
    """Transitively link repeats sharing scenario OR seed OR native initial state."""
    parent=list(range(len(identities)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen={}
    aliases=(('scenario',('scenario_sha256','scenario','sha256')),
             ('seed',('sc2_seed','seed')),('initial',('initial_state_sha256','opening')))
    for i,row in enumerate(identities):
        if not isinstance(row,dict):raise ValueError('opening identities must be dictionaries')
        keys=[]
        for kind,names in aliases:
            for name in names:
                if name in row and row[name] is not None and str(row[name]):
                    keys.append((kind,str(row[name])))
        if not keys:raise ValueError('opening has no grouping identity')
        for key in keys:
            if key in seen:parent[find(i)]=find(seen[key])
            else:seen[key]=i
    return np.asarray([str(find(i)) for i in range(len(identities))])


def build_routing_dataset(candidate_records):
    """Align collector JSON records and reject candidate-specific entry prefixes.

    candidate_records maps candidate name to episode dictionaries. Each must
    contain scenario_sha256, sc2_seed, outcome and entry fields emitted by the
    G-7 collector. Distinct action-sampling replicates are outside this helper:
    first aggregate them or supply a single frozen evaluation per opening.
    """
    names=list(candidate_records)
    if len(names)<2:raise ValueError('need multiple candidates')
    indexed={}
    for name,records in candidate_records.items():
        indexed[name]={}
        for row in records:
            key=(str(row.get('scenario_sha256','')),str(row.get('sc2_seed','')))
            if not all(key) or key in indexed[name]:raise ValueError('missing/duplicate paired opening')
            if row.get('outcome') not in ('win','loss','draw','timeout'):
                raise ValueError('missing unshaped terminal outcome')
            indexed[name][key]=row
    keys=sorted(indexed[names[0]])
    if not keys or any(set(indexed[name])!=set(keys) for name in names):
        raise ValueError('candidate panels do not contain the same openings')
    features,labels,identities=[],[],[]
    for key in keys:
        rows=[indexed[name][key] for name in names]
        ref=rows[0]
        for row in rows:
            if row.get('feature_provenance')!='decision_entry_public':
                raise ValueError('missing pre-choice entry projection')
            for field in ('entry_public_sha256','entry_prefix_sha256'):
                value=row.get(field)
                if not isinstance(value,str) or len(value)!=64 or value!=ref.get(field):
                    raise ValueError('candidates do not share a reference entry/prefix')
            if row.get('entry_step')!=ref.get('entry_step') or row.get('decision_entry_public')!=ref.get('decision_entry_public'):
                raise ValueError('candidate-dependent routing features')
        features.append(ref['decision_entry_public'])
        labels.append([row['outcome']=='win' for row in rows])
        identities.append(ref)
    return dict(features=np.asarray(features,np.float64),wins=np.asarray(labels,bool),
                groups=opening_groups(identities),candidate_names=names,
                feature_provenance='decision_entry_public',identities=identities)


def behavior_descriptor(ep):
    """Contact means native range overlap, independent of chosen action/outcome.

    Pairwise distance averages first within a contact frame, then across frames.
    Move rate averages over live unit-decision opportunities. Concentration is
    the mean modal target share on frames with >=2 legal attack orders.
    """
    live, seen = np.asarray(ep['alive'],bool),np.asarray(ep['enemy_mask'],bool)
    actions,legal = np.asarray(ep['actions'],np.int64),np.asarray(ep['legal'],bool)
    valid = np.asarray(ep['valid'],bool)
    combat = np.asarray(ep.get('combat_started',np.ones(len(valid),bool)),bool)&valid
    if (live.shape!=(len(valid),5) or seen.shape!=live.shape or actions.shape!=live.shape
            or legal.shape!=(*live.shape,11) or combat.shape!=valid.shape):
        raise ValueError('expected one unbatched episode')
    if np.any((actions<0)|(actions>=11)):
        raise ValueError('invalid primitive action')
    alive = live&combat[:,None]
    edge = np.asarray(ep['enemy_edges'])
    overlap = (edge[...,3]<=0)|(edge[...,4]<=0)
    contact = combat & (overlap & live[:,:,None] & seen[:,None,:]).any((1,2))
    pair = live[:,:,None]&live[:,None,:]&np.triu(np.ones((5,5),bool),1)
    distances = np.asarray(ep['ally_edges'])[...,2]*16.
    contact_frames = contact & (pair.sum((1,2))>0)
    spread = None
    if contact_frames.any():
        clean = np.where(pair,distances,0.)
        spread = float((clean.sum((1,2))/np.maximum(pair.sum((1,2)),1))[contact_frames].mean())
    moves = alive & (actions>=2)&(actions<=5)
    concentration = []
    allowed = np.take_along_axis(legal,actions[...,None],-1).squeeze(-1)
    for t in np.flatnonzero(combat):
        attack = live[t] & allowed[t] & (actions[t]>=6)
        attack &= np.array([seen[t,max(0,int(action)-6)] if action>=6 else False for action in actions[t]])
        if attack.sum()>=2:
            concentration.append(float(np.bincount(actions[t,attack]-6,minlength=5).max()/attack.sum()))
    return dict(contact_spread=spread,
                combat_move_rate=float(moves.sum()/alive.sum()) if alive.any() else None,
                attack_concentration=float(np.mean(concentration)) if concentration else None,
                contact_frames=int(contact_frames.sum()),combat_unit_steps=int(alive.sum()),
                concentration_frames=len(concentration))


def behavior_coordinate_difference(a,b):
    return {key:None if a[key] is None or b[key] is None else float(a[key]-b[key]) for key in BEHAVIOR_KEYS}


def pairwise_action_disagreement(proposals,alive,legal=None):
    """Compare greedy proposals at the SAME reference histories, not own rollouts.

    proposals: [K,...,5] actions or [K,...,5,11] logits. Hidden states must be
    reconstructed from the common recorded prefix separately for each latent.
    """
    x = np.asarray(proposals)
    live = np.asarray(alive,bool)
    if x.shape[1:]==(*live.shape,11):
        if legal is not None:x=np.where(np.asarray(legal,bool)[None],x,-np.inf)
        x=x.argmax(-1)
    if x.shape[1:]!=live.shape or x.ndim<3 or live.shape[-1]!=5:
        raise ValueError('expected aligned proposals on common five-unit states')
    if not np.isin(x,np.arange(11)).all():raise ValueError('invalid reference actions')
    if legal is not None:
        allowed=np.take_along_axis(np.broadcast_to(legal,(len(x),*np.shape(legal))),x[...,None],-1).squeeze(-1)
        if np.any(~allowed&live[None]):raise ValueError('illegal reference proposal')
    support=int(live.sum())
    matrix=[]
    for a in range(len(x)):
        matrix.append([float((x[a][live]!=x[b][live]).mean()) if support else None for b in range(len(x))])
    return dict(pairwise_action_disagreement=matrix,reference_live_unit_steps=support)


def mcnemar_exact(rescued,lost):
    n=int(rescued+lost)
    if not n:return 1.
    # Stable exact binomial lower tail, valid for panels much larger than 1k.
    tail=[]
    for k in range(min(int(rescued),int(lost))+1):
        tail.append(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)-n*math.log(2.))
    maximum=max(tail)
    return min(1.,2.*math.exp(maximum)*sum(math.exp(x-maximum) for x in tail))


def paired_report(selected,baseline):
    selected,baseline=np.asarray(selected,bool),np.asarray(baseline,bool)
    rescued=int((selected&~baseline).sum())
    lost=int((~selected&baseline).sum())
    return dict(wins=int(selected.sum()),baseline_wins=int(baseline.sum()),
                rescued=rescued,lost=lost,net=rescued-lost,mcnemar_p=mcnemar_exact(rescued,lost))


def _logistic_fit(x,y,l2=.1,iterations=400):
    """Independent win estimators; no arbitrary best-candidate labels in ties."""
    mu=x.mean(0)
    scale=x.std(0)
    scale=np.where(scale>1e-8,scale,1.)
    x=(x-mu)/scale
    design=np.column_stack((np.ones(len(x)),x))
    weights=np.zeros((design.shape[1],y.shape[1]),np.float64)
    # Conservative full batch gradient step, with unpenalized intercept.
    lipschitz=.25*np.linalg.norm(design,ord=2)**2/len(x)+l2
    lr=1/max(lipschitz,1e-6)
    for _ in range(iterations):
        logit=np.clip(design@weights,-40,40)
        probability=1/(1+np.exp(-logit))
        gradient=design.T@(probability-y)/len(x)
        gradient[1:]+=l2*weights[1:]
        weights-=lr*gradient
    return weights,mu,scale


def cross_validated_router(features,wins,groups,folds=5,seed=0,l2=.1,iterations=400,
                           candidate_names=None,feature_provenance='decision_entry_public'):
    """Outer group CV with fixed hyperparameters; never fit on held-out labels.

    groups must link all repeated openings, including alternative action seeds.
    Train-fold best single candidate is the leakage-free baseline. We ALSO
    report comparison to the all-panel best single candidate, explicitly posthoc,
    as requested. Hyperparameter selection must use inner CV in future changes.
    """
    x,y=np.asarray(features,np.float64),np.asarray(wins)
    if len(groups) and isinstance(groups[0],dict):groups=opening_groups(groups)
    groups=np.asarray(groups,dtype=str)
    if (x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or groups.shape!=(len(x),)
            or not np.isfinite(x).all() or not np.isin(y,(0,1)).all() or y.shape[1]<2):
        raise ValueError('invalid aligned entry features/candidate outcomes')
    if feature_provenance!='decision_entry_public':
        raise ValueError('routing requires pre-choice public decision-entry features')
    if not np.isfinite(l2) or l2<0 or iterations<1:
        raise ValueError('invalid fixed router settings')
    distinct=np.unique(groups)
    if folds<2 or folds>len(distinct) or np.any(groups==''):
        raise ValueError('need at least one nonempty opening group per fold')
    rng=np.random.default_rng(seed)
    distinct=distinct[rng.permutation(len(distinct))]
    buckets=np.array_split(distinct,folds)
    assignment={group:i for i,bucket in enumerate(buckets) for group in bucket}
    fold_ids=np.asarray([assignment[g] for g in groups])
    predictions=np.full(len(x),-1,np.int64)
    baseline_choices=np.full(len(x),-1,np.int64)
    probabilities=np.zeros_like(y,dtype=np.float64)
    records=[]
    for i in range(folds):
        train,test=fold_ids!=i,fold_ids==i
        weights,mu,scale=_logistic_fit(x[train],y[train].astype(float),l2,iterations)
        logits=np.column_stack((np.ones(test.sum()),(x[test]-mu)/scale))@weights
        p=1/(1+np.exp(-np.clip(logits,-40,40)))
        probabilities[test]=p
        # Tie-break uses training win rate, then candidate index; never test y.
        best=int(y[train].sum(0).argmax())
        choice=p.argmax(1)
        tied=np.ptp(p,axis=1)<1e-12
        choice[tied]=best
        predictions[test]=choice
        baseline_choices[test]=best
        records.append(dict(fold=i,train_indices=np.flatnonzero(train).tolist(),
                            test_indices=np.flatnonzero(test).tolist(),
                            baseline_candidate=best,train_feature_mean=mu.tolist()))
    indices=np.arange(len(y))
    selected=y[indices,predictions].astype(bool)
    baseline=y[indices,baseline_choices].astype(bool)
    posthoc_best=int(y.sum(0).argmax())
    union=y.any(1)
    names=list(candidate_names or [f'candidate_{i}' for i in range(y.shape[1])])
    if len(names)!=y.shape[1] or len(set(names))!=len(names):raise ValueError('invalid candidate names')
    return dict(protocol='fixed_hyperparameters_group_kfold',feature_provenance=feature_provenance,
                episodes=len(x),opening_groups=len(distinct),folds=records,fold_ids=fold_ids.tolist(),
                candidate_names=names,candidate_wins=y.sum(0).astype(int).tolist(),
                selected_candidate=predictions.tolist(),oof_probabilities=probabilities.tolist(),
                heldout_router_win_rate=float(selected.mean()),
                vs_train_fold_best_single=paired_report(selected,baseline),
                vs_posthoc_best_single=dict(candidate=names[posthoc_best],**paired_report(selected,y[:,posthoc_best])),
                oracle_union_wins=int(union.sum()),oracle_union_win_rate=float(union.mean()),
                oracle_is_posthoc=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--race',choices=('protoss','zerg'),default='protoss')
    parser.add_argument('--input',type=Path,help='NPZ: features[N,D], wins[N,K], groups[N], feature_provenance')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--l2',type=float,default=.1)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(dict(race=args.race,algorithm='group-held-out logistic routing',sc2_games=0,gpu_training=0)))
        return
    if args.input is None or args.output is None:parser.error('--input and --output required')
    with np.load(args.input,allow_pickle=False) as data:
        provenance=str(data['feature_provenance'].item())
        identities=[{key:str(data[key][i]) for key in ('scenario_sha256','sc2_seed','initial_state_sha256') if key in data}
                    for i in range(len(data['features']))]
        groups=identities if identities and identities[0] else data['groups']
        report=cross_validated_router(data['features'],data['wins'],groups,args.folds,args.seed,args.l2,
                                     feature_provenance=provenance)
    destination=output_path(args.output)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':main()
