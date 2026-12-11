"""Paired local exchange and terminal wins for a one-decision-tree gate per group size."""
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean
import sys
from group_policy import FEATURES,select
from native_groups import HERE,read,write,sha

def metric(rec,n):
    if rec['start'] is None:
        return {'net':0.,'given':0.,'taken':0.,'primary_loss':0.,'core_loss':0.,'front_loss':0.,
                'group_shots_sampled':0,'core_shots_sampled':0,'friendly_alive':None,'enemy_alive':None}
    frames=rec['measure'][:n+1]; b=rec['binding']; p=b['primary'][1:]; core={a[1:] for a in b['core']}; front=b['front'][1:]
    ack=dict(given=0.,taken=0.,primary_loss=0.,core_loss=0.,front_loss=0.,group_shots_sampled=0,core_shots_sampled=0)
    for pre,post in zip(frames,frames[1:]):
        for side in (0,1):
            for key,unit in pre[side].items():
                now=post[side][key]
                loss=sum(max(0,unit[j]-now[j]) for j in (0,1))
                if side:
                    ack['given']+=loss
                    if key==p:ack['primary_loss']+=loss
                else:
                    ack['taken']+=loss
                    if key in core:ack['core_loss']+=loss
                    if key==front:ack['front_loss']+=loss
                    fired=now[0]>0 and now[2]>max(0,unit[2]-8)+.25
                    ack['group_shots_sampled']+=int(fired)
                    if key in core:ack['core_shots_sampled']+=int(fired)
    return dict(net=ack['given']-ack['taken'],friendly_alive=sum(u[0]>0 for u in frames[-1][0].values()),
                enemy_alive=sum(u[0]>0 for u in frames[-1][1].values()),**ack)

def comp(a,b):
    assert a['seed']==b['seed'] and a['scenario']==b['scenario'] and a['binding']==b['binding']
    assert (a['prefix_sha'],a['memory_sha'])==(b['prefix_sha'],b['memory_sha'])
    assert not a['measure'] or a['measure'][0]==b['measure'][0]
    n=max(0,min(len(a['measure']),len(b['measure']))-1)
    before=metric(a,n); after=metric(b,n)
    def stats(r):
        return (sum(e['original']!=e['orders'] for e in r['trace']),sum(e['role']=='cover_move' for e in r['trace']),sum(e['role'] in ('draw_contact','draw_away') for e in r['trace']))
    changed,cover,pull=stats(b)
    win=int(b['outcome']=='win')-int(a['outcome']=='win')
    diffs={key:after[key]-v for key,v in before.items() if v is not None}
    # Utility addresses differing offset ranges explicitly, cf. separate raw endpoints below.
    return dict(seed=a['seed'],start=a['start'],window=n,arm=b['used'],features=(a['binding'] or {}).get('features'),win=win,
                original=a['outcome'],candidate=b['outcome'],changed_steps=changed,relay_steps=cover,draw_steps=pull,
                utility=100*win+max(-50,min(50,diffs['net'])),delta=diffs)

def summary(cases):
    wins=sum(c['win']==1 for c in cases); losses=sum(c['win']==-1 for c in cases)
    return {'n':len(cases),'triggered':sum(c['start'] is not None for c in cases),'changed':sum(c['changed_steps']>0 for c in cases),
      'base_wins':sum(c['original']=='win' for c in cases),'candidate_wins':sum(c['candidate']=='win' for c in cases),
      'gains':wins,'losses':losses,'exact_one_sided':sum(comb(wins+losses,i) for i in range(wins,wins+losses+1))/2**(wins+losses),
      'local_delta_means':{k:round(mean(c['delta'][k] for c in cases if c['start'] is not None),3) for k in cases[0]['delta'] if any(c['start'] is not None for c in cases) and k in cases[0]['delta']},
      'relay_games':sum(c['relay_steps']>0 for c in cases),'decoy_move_games':sum(c['draw_steps']>0 for c in cases),
      'branch_counts':dict(Counter(c['arm'] for c in cases))}

def data(k):
    reg=read(HERE/'development.json')['cases'][str(k)]
    rows=[]
    for r in reg:
        d=HERE/'games/dev'/str(k)/f"{r['split']}_{r['idx']:03}"
        arms=['base','focus','relay']+(['draw'] if k>2 else [])
        original=read(d/'base/result.json')
        rows.append({arm:comp(original,read(d/arm/'result.json')) for arm in arms})
    return rows

def fit(k):
    rows=data(k); arms=list(rows[0])
    def val(arm,rs):
        return sum(r[arm]['utility'] for r in rs)-2*sum(r[arm]['changed_steps']>0 for r in rs)
    def best(rs):
        return max(arms,key=lambda arm:val(arm,rs))
    baseline=best(rows)
    trees=[(val(baseline,rows),baseline)]
    for f in FEATURES:
        values=sorted({r['base']['features'][f] for r in rows})
        for a,b in zip(values,values[1:]):
            t=round((a+b)/2,3); left=[r for r in rows if r['base']['features'][f]<=t]; right=[r for r in rows if r['base']['features'][f]>t]
            if min(len(left),len(right))<6:continue
            x,y=best(left),best(right)
            if x!=y:trees.append((val(x,left)+val(y,right)-14,{'feature':f,'threshold':t,'left':x,'right':y}))
    _,tree=max(trees,key=lambda item:item[0])
    if tree=='base':
        # Independent negative evidence requires a real frozen challenger.
        tree=max(arms[1:],key=lambda arm:val(arm,rows)); fit_selected='base'
    else:fit_selected=tree
    selected=[r[select(tree,r['base']['features'])] for r in rows]
    out={'k':k,'tree':tree,'training_preference':fit_selected,'base_case_count':len(rows),'selection_objective':'100*winDelta + clip(exchangeDelta,-50,50) - 2/game with changed orders - 14/split; min leaf size 6',
         'module_sha':sha(HERE/'group_policy.py'),'runner_sha':sha(HERE/'native_groups.py'),'fitter_sha':sha(Path(__file__)),
         'manifest_sha':sha(HERE/'holdout.json'),'all_arms':{arm:summary([r[arm] for r in rows]) for arm in arms},
         'fitted_selection':summary(selected),'cases':selected}
    write(HERE/f'tree_{k}.json',out)
    print(k,tree,'summary',out['fitted_selection'],flush=True)
def confirm(k,n):
    rows=[]
    for i in range(1,n+1):
        d=HERE/'games/confirm'/str(k)/f'devhold_{i:03}'
        rows.append(comp(read(d/'base/result.json'),read(d/'tree/result.json')))
    report={'k':k,'tree':read(HERE/f'tree_{k}.json')['tree'],'tree_sha':sha(HERE/f'tree_{k}.json'),'summary':summary(rows),'cases':rows}
    write(HERE/f'confirmation_{k}.json',report)
    print(k,report['summary'],flush=True)
if __name__=='__main__':
    cmd,*a=sys.argv[1:]
    for k in map(int,a[0].split(',')):
        if cmd=='fit':fit(k)
        else:confirm(k,int(a[1]))
