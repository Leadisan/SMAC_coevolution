"""Development-only screen of a range-margin comparator behind ex-ante contact/survival gates."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE))
from reachable_pair import NAMES,extract,choose
from train import STUDY,held,read,save
from features import engagement_reach,predicted_move,displacement,shift


def estimates(o,features,model):
    s=o['payload']['state'];own=f"u{o['owner']}";enemy=f"e{o['target']}"
    target=s['visible_enemies'].get(enemy)
    if target is None:return {}
    origin=s['allies'][own]['position']; tpos=target['position']
    reach=engagement_reach(s,own,enemy)
    if reach is None:return {}
    current=s['game_loop']; tv,_=displacement(o['prev_public'],'visible_enemies',enemy,target,current,s['step_mul'])
    ready=min(3.,max(1.,s['allies'][own]['weapon_cooldown_loops']/s['step_mul']))
    c=model['pair_model']['contact'];z={}
    for a in o['lower']:
        x=np.asarray(features[a]);frac=1/(1+np.exp(-np.clip(x[c['indices']]@c['v']+c['bias'],-30,30)))
        delta=np.array(predicted_move(s,own,a)['destination'])-np.array(origin)
        # Compute exposure robustly at short, median and long predicted distances.
        intervals=x[-10:].reshape(5,2)
        bound=[np.sum((intervals[:,0]<=f)&(f<=intervals[:,1])) for f in np.clip(frac+np.array([-.15,0.,.15]),0.,1.)]
        point=np.asarray(origin)+frac*delta
        z[a]=dict(robust_drop=bool(max(bound)<o['inputs']['standing']),cover=int(max(bound)),frac=float(frac),
                  margin=reach-math.dist(tpos,point),ready_margin=reach-math.dist(shift(tpos,tv,ready),point))
    return z


def run(roots):
    models={seed:read(HERE/'round_002'/'revised'/f'seed-{seed}'/'policy.json') for seed in (171,172,173)}
    diagnostics={};examples={}
    for dir_ in roots:
        for path in sorted(dir_.glob('*.json.gz')):
            with gzip.open(path,'rt') as f:game=json.load(f)
            if not held(game['seed']):continue
            for o in game['opportunities']:
                if o.get('selection_probability',1.)!=1.:raise ValueError('biased diagnostic shard')
                x=extract(o['payload'],o['owner'],o['target'],o['lower'],o['inputs'],o['prev_public'])
                for seed,model in models.items():
                    ref,score=choose(model,x,o['strong'])
                    signals=estimates(o,x,model)
                    for target_feature in ['margin','ready_margin']:
                        for margin_floor in [.35, .70]:
                            key=f'{seed}_{target_feature}_{margin_floor}'
                            c=diagnostics.setdefault(key,Counter())
                            options=[a for a in o['lower'] if a in signals and signals[a]['robust_drop'] and score[str(a)]['eligible']]
                            new=ref
                            if ref in options and len(options)>1:
                                c['two_safe']+=1
                                b=max(options,key=lambda a:(signals[a][target_feature],a==ref))
                                # Predicted four-step harm may not worsen beyond small prespecified tolerances.
                                if (signals[b][target_feature]-signals[ref][target_feature]>=margin_floor and
                                    score[str(b)]['loss_diff']-score[str(ref)]['loss_diff']<=.02 and
                                    score[str(b)]['death_diff']-score[str(ref)]['death_diff']<=.015):
                                    new=b
                            u=o['branches'][str(new)];v=o['branches'][str(ref)];strong=o['branches'][str(o['strong'])]
                            c.update(n=1,switch=new!=ref,fix=int(u['joint'])>int(v['joint']),reg=int(u['joint'])<int(v['joint']),
                                    selected_joint=bool(u['joint']),r2_joint=bool(v['joint']),strong_joint=bool(strong['joint']),
                                    actual_diff=int(u['actual'])-int(v['actual']),death_diff=int(v['alive4'])-int(u['alive4']),loss_diff=u['loss4']-v['loss4'])
                            if new!=ref and u['joint']!=v['joint'] and (key+str(bool(u['joint']))) not in examples:
                                examples[key+str(bool(u['joint']))]=dict(scene=game['seed'],step=o['step'],base=ref,pick=new,strong=o['strong'],signals=signals,
                                    a={str(a):{k:z[k] for k in ('known','actual','returned','joint','loss4','alive4')} for a,z in o['branches'].items()})
    return dict(scope='Internal SHA-held development scenes only. Each fixed configuration shown including no improvement. Root pools may have monitors in flight; record exact seed set on write.',counts=diagnostics,examples=examples)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--expansion',type=int,default=192)
    args=p.parse_args()
    main=STUDY/'data'; allfiles=[main/'shards'/f"{r['sc2_seed']}.json.gz" for r in read(main/'manifest.json')['episodes']]
    allfiles+=[main/'expansion/shards'/f"{r['sc2_seed']}.json.gz" for r in read(main/'expansion/manifest.json')['episodes'][:args.expansion]]
    assert all(f.exists() for f in allfiles)
    class Files:
        def glob(self,_):return allfiles
    result=run([Files()]);result['n_input_scenes']=len(allfiles);save(args.out,result)
