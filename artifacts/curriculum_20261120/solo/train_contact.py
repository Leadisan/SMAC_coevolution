"""Learn the attack gate and cardinal direction ordering by grouped trajectory imitation."""
from collections import Counter
import math
from learned_contact import DIRECTIONS, features, next_order
from run_solo import HERE, read, read_game, sha, write


def examples():
    data=[]
    for i,c in enumerate(read(HERE/'protocol.json')['dev']):
        game=read(HERE/f'games/dev/{i:03}/baseline/result.json')
        ep,rows=read_game(c['split'],'split_muster',c['scene'])
        for w in game['windows']:
            o=w['obs']
            if not o: continue
            row=rows[w['t']-1];actor=o['actor']; target=o['target'];u=row['allies'][actor]
            pos=u[1];goal=row['visible_enemies'][target][1]
            stride={4:2.25,73:2.25,74:2.953125}[u[0]]/2
            options=[(math.dist((pos[0]+dx*stride,pos[1]+dy*stride),goal),act)
                     for act,(dx,dy) in DIRECTIONS.items() if row['masks'][int(actor[1:])][act]]
            n=o['old'];label='attack' if n>=6 else ('move' if 2<=n<=5 else 'hold')
            assert n==row['actions'][int(actor[1:])]
            data.append(dict(seed=c['seed'],features=features(o),label=label,order=n,
                             target=int(target[1:]),options=options))
    return data


def fit(data):
    # Lower-complexity features precede real-valued surrogates on perfect ties.
    ranked=[]
    for k in data[0]['features']:
        values=sorted(set(r['features'][k] for r in data))
        if len(values)<2:continue
        for low,high in zip(values,values[1:]):
            cutoff=(low+high)/2
            for direction in (True,False):
                errors=sum(((r['features'][k]>cutoff)==direction)!=(r['label']=='attack') for r in data)
                ranked.append((errors, len(values), list(data[0]['features']).index(k), k,cutoff,direction))
    errors,_,_,k,cutoff,direction=min(ranked)
    model={'gate':dict(feature=k,threshold=cutoff,when_greater=direction)}
    candidates=[]
    moves=[r for r in data if r['label']=='move']
    for ordinal,ranker in enumerate(('closer','farther','lower_id','higher_id')):
        model['movement_ranker']=ranker
        mistakes=sum(next_order(model,r['features'],r['options'],1)[1]!=r['order'] for r in moves)
        candidates.append((mistakes,ordinal,ranker))
    model['movement_ranker']=min(candidates)[2]
    return model


def check(model,rows):
    counts=Counter()
    for r in rows:
        intent,order=next_order(model,r['features'],r['options'],1)
        if intent=='attack':order=6+r['target']
        counts[r['label']+'_rows']+=1
        counts[r['label']+'_correct']+=int(order==r['order'])
        counts['fallback']+=int(intent=='fallback')
    return counts


if __name__=='__main__':
    data=examples()
    grouped=sorted(set(r['seed'] for r in data))
    keys={seed:i%4 for i,seed in enumerate(grouped)}
    folds=[]
    for index in range(4):
        train=[r for r in data if keys[r['seed']]!=index]
        validate=[r for r in data if keys[r['seed']]==index]
        trained=fit(train)
        folds.append(dict(fold=index,seeds=len(set(r['seed'] for r in validate)),model=trained,
                          counts=dict(check(trained,validate))))
    model=fit(data)
    model.update(n_games=len(grouped),n_rows=len(data),train=dict(check(model,data)),folds=folds,
                 inputs_sha={'protocol':sha(HERE/'protocol.json'),'train_script':sha(HERE/'train_contact.py'),
                             'executor':sha(HERE/'learned_contact.py')})
    write(HERE/'learned_model.json',model)
    print(model['gate'],model['movement_ranker'],model['train'],flush=True)
