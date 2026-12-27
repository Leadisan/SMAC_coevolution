"""Check every accepted experiment decision, recompute dev routing, and freeze held-out schedules."""
from panels2 import *
from train2 import score_route
from collections import Counter
import sys

def audit_call(d,k):
    a=load(d/'plans'/(k+'.json'))
    acc=load(d/'calls'/k/'accepted.json')
    f=d/'calls'/k/acc['attempt']
    meta=load(f/'result.json')
    prompt=(f/'prompt.txt').read_text()
    assert acc['answer']==a==load(f/'response.json') and acc['receipt']==meta
    assert meta['effort']=='high' and meta['model_requested']=='gpt-6.3-astra'
    assert meta['status']=='complete' and meta['returncode']==0 and meta['model_reported'] in [None,'gpt-6.3-astra']
    assert meta['response_sha256']==digest(a) and meta['prompt_sha256']==sha(f/'prompt.txt')
    assert meta['events_sha256']==sha(f/'events.jsonl')
    init,tail=prompt.split('\n{"next_round":',1)
    payload='{"next_round":'+tail.splitlines()[0]
    assert acc['signature']==digest(['gpt-6.3-astra','high',init+'\n'+payload,load(f/'schema.json')])
    arm,r=k[:-1],int(k[-1])
    expect=[dict(index=0,measurements=load(d/'base.json')['card'])]
    for i in range(1,r):
        b=compose(None,arm,i)
        t=dict(index=i,decision=load(d/'plans'/(b+'.json')),measurements=None)
        if arm!='open':
            row=load(d/(b+'.json'))
            t.update(measurements=row['card'],realized_subgoal_support=[l['hits'] for l in row['ledger']])
            assert (d/(b+'.json')).stat().st_mtime<=meta['started_unix']
        expect.append(t)
    assert json.loads(payload)==acc['payload']==dict(next_round=r,trajectory=expect)
    assert len(a['routes'])==8 and all(z in PLANLIST for z in a['routes'])
    assert len(set(z['skill'] for z in a['demands']))==len(a['demands'])
    return meta

def check(s,dev,partial=False):
    d=root(s)
    paths={}
    training=[array(s,i) for i in range(10)]
    hashes=[digest(x.tolist()) for x in training]
    for arm in ARMS:
        if partial and arm not in ('ppo','stats','router'):continue
        budget=0
        last=None
        for i in range(5):
            k=compose(s,arm,i)
            row=load(d/(k+'.json'))
            assert row['parent']==last and row['round']==i
            assert row['origin']==(load(d/(last+'.json'))['sha'] if last else None)
            assert len(row['ledger'])==2
            budget+=sum(v['steps'] for v in row['ledger'])
            last=k
            if k in paths:continue
            assert row['spec']==decision(s,arm,i)
            assert row['sha']==sha(d/(k+'.npz')) and row['dev_sha']==sha(d/(k+'_dev.npz'))
            for t,v in enumerate(row['ledger'],start=i*2):
                assert v['batch']==t and v['random_key']==s*100+t and v['steps']==B*T
                assert v['panel']==hashes[t] and min(v['active'])>0 and min(v['policy_l2'])>0
                assert np.isfinite(v['cost']).all() and len(v['cost'])==5
                assert v['support']==intervention(row['spec'],training[t])[-1]
            with np.load(d/(k+'_dev.npz')) as z:
                e,a=z['times'],z['actions']
                assert e.shape==(8,B,12) and a.shape==(8,T,B,3)
                assert np.array_equal((e[:,:,8]<=T),(a[:,:,:,0]==15).any(1))
                assert score_route(e,dev)==row['card'] and row['best']==row['card']['best']
            paths[k]=row['sha']
        assert budget==102400
    return paths
def seal(partial=False):
    dev=np.load(OUT/'dev.npy')
    ids=np.load(OUT/'eval_ids.npy')
    train=np.load(OUT/'train_ids.npy')
    assert len(set(ids)&set(train))==0 and len(np.unique(ids))==6144
    for n,i,j,k in [('dev',0,1024,9911),('confirm',1024,2048,9912),('test',2048,6144,9913)]:
        assert np.array_equal(sample(ids[i:j],k),np.load(OUT/(n+'.npy')))
    for line in (OUT/'before_base.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1)
        assert sha(p)==h
    paths={}
    calls=Counter()
    hashes={}
    for s in SEEDS:
        d=root(s)
        paths[s]=check(s,dev,partial)
        if partial:continue
        for k in ['open1','open2','open3','open4','full2','full3','full4','late4']:
            m=audit_call(d,k)
            calls[str(m['model_reported'])]+=1
        assert len(paths[s])==27
        for p in d.rglob('*'):
            if p.is_file():hashes[str(p.relative_to(OUT))]=sha(p)
    print('verified',sum(len(x) for x in paths.values()),'checkpoints',dict(calls),flush=True)
    if partial:return
    assert max((root(s)/'plans/open4.json').stat().st_mtime for s in SEEDS)<min((root(s)/'open1.npz').stat().st_mtime for s in SEEDS)
    m=D.parent/'craft_coop'
    files=list(D.glob('*.py'))+list(D.glob('*.sh'))+[m/p for p in ['native.py','split.py','engine.py','env.sh']]+[D.parent/'coev_v5/llm_driver.py',D.parent/'protocol.py']
    files+=list((m/'MA-Craftax/craftax/craftax_coop').rglob('*.py'))
    lock=dict(supplement=sha(OUT/'diagnostic_plan.md'),models=dict(calls),sources={str(p.relative_to(D.parent)):sha(p) for p in files},
            before=sha(OUT/'before_base.sha256'),test=sha(OUT/'test.npy'),files=hashes,
            schedules={str(s):digest(schedule(s)) for s in SEEDS})
    p=OUT/'sealed.json'
    if p.exists():assert load(p)==lock
    else:save_json(p,lock)
    print('seal',sha(p))
if __name__=='__main__':seal('partial' in sys.argv)
