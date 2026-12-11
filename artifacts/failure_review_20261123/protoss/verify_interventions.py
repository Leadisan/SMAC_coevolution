"""Verify native receipts, actions through the intervention, and original deterministic control."""
from collections import Counter,defaultdict
from diagnostic_cases import HERE, ARCH, read, save, load, get_rows
from population import sha
import gzip,json

def native_game(job):
    base=HERE/'games'/str(job['seed'])/job['mode']
    completion=read(base/'complete.json');folder=base/str(completion['attempt']);p=folder/'result.json'
    assert sha(p)==completion['sha'];r=read(p)
    assert sha(folder/'trace.jsonl.gz')==r['trace_sha'] and sha(folder/'episode.SC2Replay')==r['archive']['replay_sha256']
    with gzip.open(folder/'trace.jsonl.gz','rt') as f: t=[json.loads(v) for v in f]
    return r['episode'],t,folder

def run():
    rows=get_rows();rs=[];counters=defaultdict(Counter)
    for j in read(HERE/'interventions.json')['cases']:
        ar=rows[j['seed']]
        ep,t,folder=native_game(j);mode=j['mode']
        r=ar['both' if mode=='omit' else 'baseline'];rt=load(r)
        assert ep['initial_state_sha256']==r['initial'] and ep['scenario_sha256']==r['scenario'] and ep['sc2_seed']==j['seed']
        if mode=='control':
            assert len(t)==len(rt) and ep['outcome']==r['outcome']
            for x,y in zip(t,rt):
                assert x==y,(j['seed'],x['step'])
        else:
            k=j['step']-1
            for i in range(k):
                x,y=t[i],rt[i]
                assert all(x[key]==y[key] for key in ('before','actions','p0','owner','skill','target','masks','native','visible_enemies','allies')),(j['seed'],i)
            x,y=t[k],rt[k]
            assert all(x[key]==y[key] for key in ('before','p0','owner','skill','target','masks','visible_enemies','allies'))
            diff=[i for i in range(5) if x['actions'][i]!=y['actions'][i]]
            assert diff==[int(j['actor'][1:])]
            assert x['actions'][diff[0]]==(j['old'] if mode=='omit' else j['new'])
            if mode in ('only','omit'):
                opp=load(ar['baseline' if mode=='omit' else 'both'])
                assert x['actions']==opp[k]['actions']
                if len(t)>k+1 and len(opp)>k+1:assert t[k+1]['before']==opp[k+1]['before']
        counters[(j['base'],j['combined'],mode)][ep['outcome']]+=1
        rs.append(dict(**j,branch=ep['outcome'],steps=ep['steps'],info=ep['info'],evidence=str(folder.relative_to(HERE)),matched_prefix=j['step']-1 if mode!='control' else len(t),verified=True))
    save(HERE/'verified_interventions.json',rs)
    for k,v in counters.items():print(k,dict(v))
    for j in rs:
        if j['mode'] in ('escape','cover') and j['branch']!='loss':
            print('rescued originally shared loss',j)
if __name__=='__main__':run()
