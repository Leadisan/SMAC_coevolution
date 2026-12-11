"""Train shared direction-value networks on verified SC2 alternatives from development games."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from direction_score import OUTCOMES, choose, predict
from features import NAMES, extract

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
SEEDS=(171,172,173)
BASE_SHA='7a3639126ee039ad1519b975e1cc155b3f084509189b84fa561e984af1f49a18'

def read(path):
    return json.loads(Path(path).read_text())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'));f.write('\n')

def held(seed):
    return int(hashlib.sha256(f'scene-split-v1-{seed}'.encode()).hexdigest()[:12],16)%5==0

def load_cases(manifest):
    groups=[]
    for p,signature in manifest.items():
        path=STUDY/p
        assert digest(path)==signature
        with gzip.open(path,'rt') as stream:
            game=json.load(stream)
        for o in game['opportunities']:
            features=extract(o['payload'],o['owner'],o['target'],o['lower'],o['inputs'],o['prev_public'])
            outcomes={}
            for a in o['lower']:
                b=o['branches'][str(a)]
                # The first three labels estimate confirmed outcomes across every
                # opportunity. Unknown exposure contributes no certified success.
                # Track unknown explicitly with its own classifier and reports.
                actual=bool(b['known'] and b['accepted'] and b['displaced'] and b['actual'])
                joint=bool(actual and b['returned'])
                assert actual==b['actual'] and joint==b['joint']
                outcomes[a]=[float(y) for y in (joint, joint and b['alive4'], actual, b['loss4'], not b['alive4'], b['known'])]
            assert len(features)>=2 and set(features)==set(outcomes) and o['strong'] in features
            groups.append(dict(scene=game['seed'],step=o['step'],owner=o['owner'],target=o['target'],
                               strong=o['strong'],features=features,outcomes=outcomes))
    return groups

def arrays(cases):
    xs=[]; ys=[]; ws=[]; lhs=[];rhs=[];ps=[]
    for item in cases:
        group=[]
        for a in sorted(item['features']):
            group.append(len(xs));xs.append(item['features'][a]);ys.append(item['outcomes'][a])
            ws.append(1/len(item['features']))
        num=len(group)*(len(group)-1)/2
        for i,a in enumerate(group):
            for b in group[i+1:]:
                lhs.append(a);rhs.append(b);ps.append(1/num)
    return (torch.tensor(xs,dtype=torch.float32),torch.tensor(ys,dtype=torch.float32),
            torch.tensor(ws),torch.tensor(lhs),torch.tensor(rhs),torch.tensor(ps))

def decision_for(contract, arm):
    if contract.get('decision')!='train':raise ValueError('Model has not authorized this round of training')
    d={k:contract[k] for k in ('label_mode','switch_margin','loss_weight')}
    assert d['label_mode'] in ('safe_return','joint_only') and d['loss_weight'] in (.5,1.) and d['switch_margin'] in (.02,.05,.10)
    return {'arm':arm,**d}

def utility(y,d):
    if d['arm']=='control':
        return y[:,0]
    j=1 if d['label_mode']=='safe_return' else 0
    return y[:,j]+.35*y[:,2]-d['loss_weight']*(y[:,3]+y[:,4])

def train(cases, seed, d):
    torch.manual_seed(seed)
    x,y,weight,l,r,pw=arrays(cases)
    mean=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(.1)
    x=((x-mean)/scale).clamp(-5,5)
    net=nn.Sequential(nn.Linear(len(NAMES),40),nn.Tanh(),nn.Linear(40,24),nn.Tanh(),nn.Linear(24,len(OUTCOMES)))
    init=hashlib.sha256(b''.join(a.detach().numpy().tobytes() for a in net.parameters())).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01)
    true_diff=utility(y,d)[l]-utility(y,d)[r]
    stats=[]
    for e in range(120):
        net.train()
        logits=net(x)
        prob=logits.sigmoid()
        # Balanced by location: every decision counts once independent of how many
        # valid candidate directions happened to be available at that observation.
        side=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none').mean(1)
        fit=(side*weight).sum()/weight.sum()
        val=utility(prob,d)
        errors=nn.functional.smooth_l1_loss(val[l]-val[r],true_diff,reduction='none',beta=.40)
        rank=(pw*errors).sum()/pw.sum()
        loss=fit+rank
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.0,error_if_nonfinite=True)
        opt.step()
        if e in (0,39,79,119):stats.append({'epoch':e+1,'fit':float(fit.detach()),'pair':float(rank.detach())})
    layers=[{'weight':m.weight.detach().tolist(),'bias':m.bias.detach().tolist()} for m in net if isinstance(m,nn.Linear)]
    params=dict(kind='stalker_directions_only_v1',base_sha256=BASE_SHA,features=list(NAMES),mean=mean.tolist(),scale=scale.tolist(),layers=layers,decision=d)
    assert np.max(np.abs(predict(params,arrays(cases)[0].numpy())-net(x).sigmoid().detach().numpy()))<8e-6
    return params,stats,init

def summarize(cases,params):
    changes=Counter();metrics=Counter();details=[];scenes={}
    for state in cases:
        ref=state['strong']; a,scores=choose(params,state['features'],ref)
        strong=state['outcomes'][ref]; selected=state['outcomes'][a]
        key=str(state['scene'])
        if key not in scenes:scenes[key]={'states':0,'joint_diff':0.,'actual_diff':0.,'loss_diff':0.,'death_diff':0.}
        scenes[key]['states']+=1
        for i,(k,v,b) in enumerate(zip(OUTCOMES,selected,strong)):
            metrics['selected_'+k]+=v;metrics['strong_'+k]+=b
            if k+'_diff' in scenes[key]:scenes[key][k+'_diff']+=v-b
        changes['changed']+=a!=ref
        changes['fixes']+=selected[0]>strong[0];changes['regressions']+=selected[0]<strong[0]
        changes['oracle_joint']+=max(v[0] for v in state['outcomes'].values())
        details.append(dict(scene=state['scene'],step=state['step'],owner=state['owner'],target=state['target'],strong=ref,choice=a,
                            observed=state['outcomes'],predicted=scores))
    return dict(n=len(cases),n_scenes=len(scenes),**changes,**metrics,scenes=scenes),details

def training_files(limit):
    data=STUDY/'data'
    manifest=read(data/'manifest.json')
    ids={r['sc2_seed'] for r in manifest['episodes'][:limit]}
    if len(ids)!=limit:raise ValueError('manifest does not contain requested training scene count')
    paths=[data/'shards'/f'{i}.json.gz' for i in sorted(ids)]
    if not all(p.is_file() for p in paths):raise ValueError(f'Incomplete cohort: {sum(p.is_file() for p in paths)} of {limit}')
    # The eight previous development scenes are fully re-collected under this
    # protocol, and remain a separate diagnostic rather than training samples.
    return {str(p.relative_to(STUDY)):digest(p) for p in paths}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--round',type=int,required=True);parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--scenes',type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    contract=read(args.contract)
    dest=HERE/f'round_{args.round:03d}'
    manifest=training_files(args.scenes)
    cases=load_cases(manifest)
    train_set=[t for t in cases if not held(t['scene'])]
    dev_set=[t for t in cases if held(t['scene'])]
    assert train_set and dev_set
    save(dest/'freeze.json',dict(data_sha256=manifest,contract_sha256=digest(args.contract),source_sha256={f:digest(HERE/f) for f in ('features.py','direction_runtime.py','direction_score.py','train.py')},round=args.round,
            train_scene_ids=sorted({r['scene'] for r in train_set}),validation_scene_ids=sorted({r['scene'] for r in dev_set}),train_cases=len(train_set),validation_cases=len(dev_set),prior='frozen strong rule, same time and legal improving directions only',seeds=SEEDS,
            fitter='shared 40/24 tanh MLP, fixed120 epochs; all six branch outcome heads fitted, pairwise Huber on realized arm utility; each fork weighted equally; fixed .005 AdamW'))
    init={}
    summaries={}
    for arm in ('control','revised'):
        d=decision_for(contract,arm)
        for seed in SEEDS:
            path=dest/arm/f'seed-{seed}'
            params,stats,initial=train(train_set,seed,d)
            if seed in init:assert initial==init[seed]
            init[seed]=initial
            save(path/'policy.json',params)
            result,details=summarize(dev_set,params)
            save(path/'validation_choices.json',details)
            summaries[f'{arm}_{seed}']=dict(initial_sha256=initial,checkpoint_sha256=digest(path/'policy.json'),epochs=120,objective_history=stats,validation=result)
    save(dest/'training_audit.json',dict(status='complete',preparation=digest(dest/'freeze.json'),models=summaries))
    print(json.dumps({a:{k:s['validation'][k] for k in ('n','n_scenes','changed','fixes','regressions','selected_joint','strong_joint','selected_actual','strong_actual')} for a,s in summaries.items()}))

if __name__=='__main__':main()
