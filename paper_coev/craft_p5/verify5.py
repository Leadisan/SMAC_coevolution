from records import *
import multiprocessing
from queue4 import jobs,planned,done
from coach5 import *
import units
def check_request(s,k,data,body,form,origin):
    out=root(s)/'calls'/k
    result=load(out/'accepted.json')
    q=out/result['attempt']
    meta=load(q/'result.json')
    assert result['payload_sha']==digest(data) and meta==result['receipt']
    raw=(q/'prompt.txt').read_text()
    prompt=PROMPT+body+'\n'+json.dumps(data,sort_keys=True,separators=(',',':'))
    assert raw==prompt or raw.startswith(prompt+'\nPrevious response failed validation:')
    assert load(q/'schema.json')==form and load(q/'response.json')==result['answer']
    assert meta['model_requested']==MODEL and meta['effort']=='high'
    assert meta['model_reported']in (None,MODEL) and meta['returncode']==0 and meta['status']=='complete'
    assert meta['events_sha256']==sha(q/'events.jsonl') and meta['prompt_sha256']==sha(q/'prompt.txt')
    assert meta['response_sha256']==digest(result['answer'])
    assert origin.stat().st_mtime<=meta['started_unix']
    return result['answer'],meta
def checkpoints(s,k):
    d=root(s)
    q=load(d/(k+'.json'))
    assert q['model']==sha(d/(k+'.npz'))
    for v,layout in [('dev','dev'),('last','probe'if k=='base'else None)]:
        file=d/(k+'_'+v+'.npz')
        assert q[v+'sha']==sha(file)
        f,_=check_record(file,B,np.load(W/(layout+'.npy')) if layout else None)
        assert f[-1,:,22].sum()==(q['dev']if v=='dev'else q['ledger'][-1])['wins']
    return q
def lock(s):
    early=s in PAIRS
    d=root(s)
    base=checkpoints(s,'base')
    z=root(parent(s))/'common'
    init=load(z/'training.json')
    assert base['source']==init['hashes']
    for stage in ['18','32']:assert init['hashes'][stage]==sha(z/('weights'+stage+'.npz'))
    if early:
        for t,row in enumerate(init['ledger']):
            assert row['panel']==digest(array(s,t).tolist()) and row['rng']==s*1000+t*20 and min(row['actor_delta'])>0
    with np.load(z/'weights18.npz')as e,np.load(z/'weights32.npz')as l,np.load(d/'base.npz')as w:
        weights=[w[n] for n in w.files[:6]]
        for i,n in enumerate(w.files[:6]):
            assert np.array_equal(weights[i][:2],e[n][:2])
            assert np.array_equal(weights[i][2],(e if early else l)[n][2])
        assert all(not w[n].any() for n in w.files[6:])
    partial='partial' in sys.argv
    panels={t:digest(array(s,t).tolist()) for t in list(range(32,41))+list(range(48,51))}
    calls=[]
    for k in (['initial','rank','units'] if early else [])+['pre','full2','full3','late3']:
        if partial and not (d/'calls'/k/'accepted.json').exists():continue
        if k=='initial':
            a,m=check_request(s,k,initial_data(s),FIRST,obj(A=schema,B=schema),d/'base.json')
            for n,i in zip('AB',order(s)):assert filtered(a[n])==load(root(i)/'plans/open1.json')
        elif k=='rank':
            data,sc=ranking_data(s)
            a,m=check_request(s,k,data,RANK,RANK_FORMAT,d/'plans/open1.json')
            for j0,(n,i) in enumerate(zip('AB',order(s))):
                q=load(root(i)/'plans/rank.json')
                for h,arm in q['mapping'].items():
                    lib=decision(i,arm,1,[])['invent']
                    assert data['options'][h]==[{k1:v[k1]for k1 in ('gate','features','reward')}for v in lib]
                    assert np.isclose(sc[h][j0],q['scores'][h])
                assert q['gpt']==[q['mapping'][h]for h in a[n]['ranking']]
                assert q['stat']==[q['mapping'][h]for h in sorted(sc,key=lambda h:-sc[h][j0])]
        elif k=='units':
            data,sc=units.unit_data(s)
            a,m=check_request(s,k,data,units.TASK,obj(A=text,B=text,common=text,prediction=text),d/'plans/open1.json')
            q=load(d/'plans/units.json')
            assert q['pool']==units.pool(s) and q['shared']==a['common']
            for n,i in zip('AB',order(s)):
                assert q['gpt'][str(i)]==a[n] and q['stat'][str(i)]==max(sc[i],key=sc[i].get)
        elif k=='pre':
            a,m=check_request(s,k,build(s,'open',2),PRE,obj(second=schema,third=schema),d/'plans/open1.json')
            for i,label in enumerate(['second','third'],2):assert a[label]==load(d/f'plans/open{i}.json')
        else:
            r=int(k[-1]);arm=k[:-1]
            a,m=check_request(s,k,build(s,arm,r),LATER,schema,d/(key(arm,r-1)+'.json'))
            assert a==load(d/'plans'/(k+'.json'))
        calls.append(dict(team=s,phase=k,**m))
    hashes={f'{s}/base':sha(d/'base.json')}
    for arm,r in jobs():
        k=key(arm,r)
        if partial and not done(s,k):continue
        q=checkpoints(s,k)
        prev=key(arm,r-1)
        old=load(d/(prev+'.json'))
        assert q['parent']==prev and q['origin']==old['model'] and q['round']==r
        plan=decision(s,arm,r,old['bank'])
        assert q['plan']==plan and q['bank']==extend(old['bank'],plan)
        validate(q['bank'])
        stamp=(d/(k+'.npz')).stat().st_mtime
        assert (d/'plans/rank.json').stat().st_mtime<=stamp
        if arm=='open':assert (d/'plans/open3.json').stat().st_mtime<=stamp
        if arm in ('full','late'):assert (d/'plans'/(k+'.json')).stat().st_mtime<=stamp
        if arm=='stats' and r==1:assert plan==stats(s,1,[])
        assert len(q['ledger'])==3
        for v,t in zip(q['ledger'],steps(r)):
            assert v['rng']==parent(s)*1000+t*20 and v['panel']==panels[t] and v['steps']==B*T
            assert len(v['loss'])==5 and np.isfinite(v['loss']).all() and min(v['exposure'])>0
            assert min(v['actor_delta'][:2])>0 and (v['actor_delta'][2]==0)==(arm in DIAG)
        with np.load(d/(k+'.npz'))as learned,np.load(d/(prev+'.npz'))as prevw:
            assert learned['arr_6']==prevw['arr_6']+15
            assert learned['arr_5'].shape[-1]==padded(q['bank'])
            assert not learned['arr_5'][:,:,dim(q['bank']):].any()
            if arm in DIAG:
                for j0,v in enumerate(weights):assert np.array_equal(learned['arr_'+str(j0)][2],v[2])if j0!=5 else not learned['arr_5'][2].any()
            changes=learned['arr_5'].copy()
            changes[:,:,:prevw['arr_5'].shape[-1]]-=prevw['arr_5']
            assert np.allclose(np.linalg.norm(changes,axis=(0,1))[:dim(q['bank'])],q['skill_change'])
        hashes[f'{s}/{k}']=sha(d/(k+'.json'))
    unit={}
    if not partial or (root(parent(s))/'plans/units.json').exists():
        for draw,name,bank in units.schedule(s):
            p=units.path(s,draw,name)
            if partial and not p.with_suffix('.json').exists():continue
            assert (root(parent(s))/'plans/units.json').stat().st_mtime<=p.with_suffix('.npz').stat().st_mtime
            q=load(p.with_suffix('.json'))
            assert q['model']==sha(p.with_suffix('.npz')) and q['bank']==bank and len(q['ledger'])==3
            for row,t in zip(q['ledger'],steps(1)):
                assert row['panel']==panels[t+draw*16] and row['rng']==parent(s)*1000+(t+draw*16)*20
                assert row['actor_delta'][2]==0 and min(row['actor_delta'][:2])>0
            with np.load(p.with_suffix('.npz'))as w:
                for v,n in zip(weights[:5],w.files):assert np.array_equal(w[n][2],v[2])
                assert not w['arr_5'][2].any()
            unit[f'{s}/{draw}_{name}']=sha(p.with_suffix('.json'))
    return hashes,unit,calls
def verify():
    partial='partial'in sys.argv
    ids=np.load(W/'eval_ids.npy')
    assert len(np.unique(ids))==5120 and not len(np.intersect1d(np.load(W/'train_ids.npy'),ids))
    for tag,x,k in [('probe',ids[:B],815),('dev',ids[B:2*B],816),('confirm',ids[2*B:3*B],818),('test',ids[3*B:],817)]:
        assert np.array_equal(layouts(x,k),np.load(W/(tag+'.npy')))
    assert np.array_equal(equip(np.load(W/'test.npy'),np.random.default_rng(251888).permutation(np.tile([1,2,3,4],512))),np.load(W/'ood.npy'))
    for manifest in ['warm','initial','before','units']+([]if partial else ['analysis']):
        for line in (W/(manifest+'.sha256')).read_text().splitlines():
            h,path=line.split(maxsplit=1)
            assert sha(path)==h,path
    hashes={};unit={};calls=[]
    with multiprocessing.Pool(8)as proc:
        for a,b,c in proc.map(lock,SEEDS):hashes.update(a);unit.update(b);calls.extend(c)
    print('verified stages',len(hashes),'extra',len(unit),'calls',len(calls),flush=True)
    if partial:return
    assert len(hashes)==768 and len(calls)==176
    for phase in ['main','unit']:
        assert (W/f'logs/{phase}.exit').read_text().strip()=='0'
        for g in range(4):assert (W/f'logs/{phase}.{g}.log').read_text().splitlines()[-1].startswith('complete')
    assert (W/'logs/plan.log').read_text().splitlines()[-1].startswith('complete')
    save_json(W/'requests.json',calls)
    rec=dict(stages=hashes,units=unit,deploy={str(s):digest(schedule(s))for s in SEEDS},requests=sha(W/'requests.json'),
        analysis=sha(W/'analysis.sha256'),calls=len(calls),reported=sorted({str(m['model_reported'])for m in calls}),
        test=sha(W/'test.npy'),confirm=sha(W/'confirm.npy'),ood=sha(W/'ood.npy'))
    if (W/'sealed.json').exists():assert rec==load(W/'sealed.json')
    else:save_json(W/'sealed.json',rec)
if __name__=='__main__':verify()
