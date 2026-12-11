"""Verify actual game identities, legal commands, causal prefixes, replay and trace bytes."""
import argparse,gzip,hashlib,json,math
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def write(name,obj): (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def get_trace(path):
    with gzip.open(path,'rt') as f:return json.load(f)
def result_type(name):
    if name=='timeout':return 'draw'
    assert name in ('win','loss','draw');return name
def firing_proxy(tr,i,a):
    if i+1>=len(tr) or a not in tr[i+1]['allies']:return None
    before=tr[i]['allies'][a][3];after=tr[i+1]['allies'][a][3]
    return after>max(0,before-8)+.5
def local_window(tr,k,actors):
    final=min(len(tr)-1,k+4)
    return {'window':final-k,'observed_own_releases':{a:sum(firing_proxy(tr,i,a)==True for i in range(k,final) if a in tr[i]['allies']) for a in actors},
            'own_end_health':{a:tr[final]['allies'].get(a,[None,None,0])[2] for a in actors},
            'whole_team_health':sum(u[2] for u in tr[final]['allies'].values())}
def compare(tr,alt):
    idx=next((i for i,(x,y) in enumerate(zip(tr,alt)) if x['actions']!=y['actions']),None)
    for x,y in zip(tr[:idx+1 if idx is not None else None],alt):
        for key in ('allies','enemies','masks'):
            assert x[key]==y[key],(key,x['step'],idx)
    if idx is None:
        assert len(tr)==len(alt)
        return None
    a,b=tr[idx],alt[idx];actors=[f'u{i}' for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y]
    return dict(step=idx+1,actors=actors,prior_orders=a['actions'],new_orders=b['actions'],
                public_source=b['mode'],before=local_window(tr,idx,actors),after=local_window(alt,idx,actors))
def summary(vs,allrows):
    gains=sum(r['base']!='win' and r['new']=='win' for r in vs)
    lost=sum(r['base']=='win' and r['new']!='win' for r in vs)
    n=len(vs);k=sum(r['new']=='win' for r in vs);z=1.95996398454;p=k/n;var=p*(1-p)/n
    scale=1+z*z/n;c=(p+z*z/(2*n))/scale;w=(z/scale)*math.sqrt(var+z*z/(4*n*n))
    d=gains+lost
    pval=min(1,2*sum(math.comb(d,i) for i in range(min(gains,lost)+1))/2**d)
    return dict(n=n,baseline_wins=sum(r['base']=='win' for r in vs),candidate_wins=k,
        rescued=gains,lost=lost,changed=sum(r['divergence'] is not None for r in vs),
        first_step=sum(r['divergence'] is not None and r['divergence']['step']==1 for r in vs),
        tree_offered=sum(r['tree_offered'] for r in allrows),tree_approved=sum(r['tree_approved'] for r in allrows),
        relay_applied=sum(r['relay'] for r in allrows),outcomes=dict(Counter(r['new'] for r in vs)),paired_p=pval,wilson95=[c-w,c+w])
def run(label):
    if label=='pilot':
        splits=['Test1','Test2','Test3'];arms=['join_line','relay_guard','target_tree','both_tracks'];rowsname='native_rows.json'
    elif label=='confirmation':
        splits=['Confirm1','Confirm2','Confirm3'];arms=['join_line','both_tracks'];rowsname='confirmation_rows.json'
    elif label=='attribution':
        splits=['Confirm1','Confirm2','Confirm3'];arms=['join_line','relay_guard','target_tree','both_tracks'];rowsname='attribution_rows.json'
    elif label=='dev':
        splits=['Dev'];arms=['join_line','relay_open','relay_guard','implicit_support'];rowsname='development_rows.json'
    else:raise ValueError(label)
    rows=[];effects={a:[] for a in arms[1:]};manifest_seeds=set(); scenarios=set();totalerr=0
    for s in splits:
        panel=read(HERE/'panels'/(s+'.json'))
        for i,ep in enumerate(panel['episodes'],1):
            reference=None;reference_trace=None
            seed=ep['sc2_seed'];assert seed not in manifest_seeds and ep['sha256'] not in scenarios
            scenarios.add(ep['sha256']);manifest_seeds.add(seed)
            for arm in arms:
                folder=HERE/'games'/s/arm/f'{i:03}';p=folder/'result.json';r=read(p)
                assert r['arm']==arm and r['seed']==seed and r['scenario']==ep['sha256']
                assert r['trace_sha']==sha(folder/'trace.json.gz') and r['replay_sha']==sha(folder/'episode.SC2Replay')
                assert r['source']==read(HERE/'locks'/(arm+'.json'))
                tr=get_trace(folder/'trace.json.gz')
                assert len(tr)==r['steps'] and all(len(f['actions'])==5 and all(mask[v] for mask,v in zip(f['masks'],f['actions'])) for f in tr)
                totalerr+=r['errors']
                result=result_type(r['outcome']);tree_offered=any('tree_accept_' in f['mode'] or 'tree_keep_' in f['mode'] for f in tr)
                row=dict(seed=seed,arm=arm,outcome=result,raw_outcome=r['outcome'],initial=r['initial'],scenario=r['scenario'],
                         result_path=str(p.relative_to(HERE)),split=s,tree_offered=tree_offered,tree_approved=any('tree_accept_' in f['mode'] for f in tr),
                         relay=any(f['mode'].startswith('relay_u') for f in tr),errors=r['errors'])
                rows.append(row)
                if reference is None:
                    reference=r;reference_trace=tr
                else:
                    assert reference['initial']==r['initial']
                    difference=compare(reference_trace,tr)
                    if difference is None:assert reference['outcome']==r['outcome']
                    effects[arm].append(dict(split=s,seed=seed,base=result_type(reference['outcome']),new=result,divergence=difference))
    stats={a:{k:summary([r for r in v if k=='all' or r['split']==k],[r for r in rows if r['arm']==a and (k=='all' or r['split']==k)]) for k in [*splits,'all']} for a,v in effects.items()}
    if label in ('pilot','attribution'):
        # Contribution of changing each layer while the other is held fixed.
        for lhs,rhs in [('relay_guard','both_tracks'),('target_tree','both_tracks')]:
            vv=[]
            for s in splits:
                for i,ep in enumerate(read(HERE/'panels'/(s+'.json'))['episodes'],1):
                    t1=HERE/'games'/s/lhs/f'{i:03}';t2=HERE/'games'/s/rhs/f'{i:03}'
                    diff=compare(get_trace(t1/'trace.json.gz'),get_trace(t2/'trace.json.gz'))
                    vv.append(dict(split=s,seed=ep['sc2_seed'],base=result_type(read(t1/'result.json')['outcome']),new=result_type(read(t2/'result.json')['outcome']),divergence=diff))
            stats[lhs+'->'+rhs]={'all':summary(vv,[])}
    write(rowsname,rows);write(label+'_pairs.json',effects)
    write(label+'_summary.json',dict(splits=splits,arms=arms,total_native_games=len(rows),
         complete_paired_seeds=len(manifest_seeds),distinct_scenarios=len(scenarios),native_action_error_messages=totalerr,results=stats))
    print(label,[(arm,v['all']['baseline_wins'],v['all']['candidate_wins'],v['all']['changed'],v['all']['rescued'],v['all']['lost']) for arm,v in stats.items()])
if __name__=='__main__':
    import sys
    run(sys.argv[1])
