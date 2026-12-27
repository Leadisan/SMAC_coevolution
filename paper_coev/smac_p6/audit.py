from coach import *
from paper_coev.protocol import digest
def verify(partial):
    for m in ['base','ask','train']+([]if partial else ['analysis']):
        for line in (Z/(m+'.sha256')).read_text().splitlines():
            h,p=line.split(maxsplit=1)
            assert sha(Path(p))==h,p
    cfg={};logs=[];hashes=None
    test=[panel(i)for i in range(3810000,3810000+TEST)]
    token=lambda u:digest({k:v for k,v in u.items() if k not in ('seed','meta')})
    testid=set(map(token,test))
    assert len(testid)==TEST
    for s,a,r in jobs():
        k=key(a,r)
        d=path(s)
        if partial and not (d/'plans'/(k+'.json')).exists():continue
        f=d/'calls'/k
        info=read(f/'accepted.json')
        q=f/info['attempt']
        meta=read(q/'result.json')
        data=build(s,a,r)
        assert info['receipt']==meta and read(q/'schema.json')==schema
        assert (q/'prompt.txt').read_text()==prompt(data)
        assert meta['prompt_sha256']==sha(q/'prompt.txt') and meta['events_sha256']==sha(q/'events.jsonl')
        raw=read(q/'response.json')
        assert digest(raw)==meta['response_sha256']
        plan,drops=accept(data,raw)
        assert plan==read(d/'plans'/(k+'.json')) and drops==info['dropped']
        assert meta['model_requested']==MODEL and meta['effort']=='high' and meta['model_reported']in [None,MODEL]
        assert meta['status']=='complete' and meta['returncode']==0
        assert sum(read(t)['status']=='complete'for t in f.glob('try_*/result.json'))==1
        assert (d/(key(a,r-1)+'.json')).stat().st_mtime<=meta['started_unix']
        logs.append(dict(team=s,phase=k,discarded=drops,**meta))
    for s in SEEDS:
        d=path(s)
        for a in ARMS:
            prev=None
            for r in range(4):
                k=key(a,r)
                p=d/(k+'.json')
                if partial and not p.exists():continue
                row=read(p)
                cfg[f'{s}/{k}']=sha(p)
                assert row['ck']==sha(ck(s) if not r else d/(k+'.pt'))
                h=[e['initial_state_hash']for e in row['dev']]
                if hashes is None:hashes=h
                assert h==hashes and len(set(h))==DEV
                assert [e['seed'] for e in row['dev']]==list(range(3710000,3710000+DEV))
                if r:
                    assert row['parent_model']==prev['ck'] and row['parent']==key(a,r-1)
                    assert row['rng']==s*100+r and row['actor_change']>0
                    if a=='ppo':assert not row['bank']
                    else:
                        q=d/'plans'/(k+'.json')
                        assert row['bank']==extend(prev['bank'],read(q)) and q.stat().st_mtime<=(d/(k+'.pt')).stat().st_mtime
                    assert len(row['ledger'])==BATCHES and len(row['usage'])==len(row['bank'])
                    assert len(row['weights'])==dim(row['bank'])
                    for v in row['ledger']:
                        assert v['steps']==H*N and len(v['updates'])==4 and np.isfinite(v['updates']).all() and v['updates'][0][2]<.002
                    low=4100000+SEEDS.index(s)*100000+r*20000
                    assert all(low<=e['seed']<low+20000 and token(panel(e['seed']))not in testid for e in row['training_resets'])
                prev=row
    assert not any(token(panel(i))in testid for i in range(3710000,3710000+DEV))
    print('stages',len(cfg),'requests',len(logs),flush=True)
    if partial:return
    assert len(cfg)==44 and len(logs)==28
    for phase in ['train','play','coach']:assert (Z/f'logs/{phase}.exit').read_text().strip()=='0'
    save(Z/'requests.json',logs)
    rec=dict(stages=cfg,requests=sha(Z/'requests.json'),test=digest(test),dev=hashes,analysis=sha(Z/'analysis.sha256'))
    if (Z/'sealed.json').exists():assert read(Z/'sealed.json')==rec
    else:save(Z/'sealed.json',rec)
if __name__=='__main__':verify('partial' in sys.argv)
