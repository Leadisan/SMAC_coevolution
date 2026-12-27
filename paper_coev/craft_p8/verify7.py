from records import *
import multiprocessing
from queue7 import done,planned
from upper7 import *
from channels import calls as all_calls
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
    for arm,r in all_calls():
        k=node(arm,r)
        if partial and not planned(s,k):continue
        data=build(s,arm,r)
        out=d/'calls'/k
        info=load(out/'accepted.json')
        q=out/info['attempt']
        meta=load(q/'result.json')
        assert info['payload']==digest(data) and meta==info['receipt']
        assert (q/'prompt.txt').read_text()==prompt(data)
        raw=load(q/'response.json')
        assert load(q/'schema.json')==schema
        ans,drops=accept(data,raw)
        assert info['edits']==drops and info['answer']==ans==load(d/'plans'/(k+'.json'))
        assert meta['provider']==PROVIDER and meta['model_requested']==MODEL
        assert meta['model_reported']==MODEL and meta['returncode']==0 and meta['status']=='complete'
        assert meta['events_sha256']==sha(q/'events.jsonl') and meta['prompt_sha256']==sha(q/'prompt.txt')
        assert meta['response_sha256']==digest(raw)
        for t in range(visible(arm,r)+1):
            i,j=s,key(arm,t)
            assert (root(i)/(j+'.json')).stat().st_mtime<=meta['started_unix']
        assert (d/(key(arm,r-1)+'.json')).stat().st_mtime<=meta['started_unix']
        assert sum(load(f)['status']=='complete'for f in out.glob('try_*/result.json'))==1
        calls.append(dict(team=s,phase=k,discarded=drops,**meta))
    hashes={f'{s}/base':sha(d/'base.json')}
    for arm,r,k in jobs():
        k=key(arm,r)
        if partial and not done(s,k):continue
        q=checkpoints(s,k)
        prev=key(arm,r-1)
        old=load(d/(prev+'.json'))
        assert q['parent']==prev and q['origin']==old['model'] and q['round']==r
        lib,tac,plan=decision(s,arm,r,old)
        assert q['plan']==plan and q['bank']==lib and q['tactics']==tac
        validate(lib);check_tactics(lib,tac)
        stamp=(d/(k+'.npz')).stat().st_mtime
        if arm in PLAN and not (arm=='f00' and r==3):
            assert (d/'plans'/(node(arm,r)+'.json')).stat().st_mtime<=stamp
        if arm in PLAN:
            t,dem=bits(arm,r)
            if not t:assert q['tactics']==old.get('tactics',blank())
            if not dem:assert q['bank']==old['bank']
            assert q['bank'][:len(old['bank'])]==old['bank']
        assert len(q['ledger'])==3
        for v,t in zip(q['ledger'],steps(r)):
            assert v['rng']==parent(s)*1000+t*20 and v['panel']==panels[t] and v['steps']==B*T
            assert len(v['loss'])==5 and np.isfinite(v['loss']).all() and min(v['exposure'])>0
            assert min(v["actor_delta"])>0
        with np.load(d/(k+'.npz'))as learned,np.load(d/(prev+'.npz'))as prevw:
            assert learned['arr_6']==prevw['arr_6']+15
            assert learned['arr_5'].shape[-1]==padded(q['bank'])
            assert not learned['arr_5'][:,:,dim(q['bank']):].any()
            changes=learned['arr_5'].copy()
            changes[:,:,:prevw['arr_5'].shape[-1]]-=prevw['arr_5']
            assert np.allclose(np.linalg.norm(changes,axis=(0,1))[:dim(q['bank'])],q['skill_change'])
        hashes[f'{s}/{k}']=sha(d/(k+'.json'))
    return hashes,{},calls
def verify():
    partial='partial'in sys.argv
    ids=np.load(W/'eval_ids.npy')
    assert len(np.unique(ids))==5120 and not len(np.intersect1d(np.load(W/'train_ids.npy'),ids))
    for tag,x,k in [('probe',ids[:B],1015),('dev',ids[B:2*B],1016),('confirm',ids[2*B:3*B],1018),('test',ids[3*B:],1017)]:
        assert np.array_equal(layouts(x,k),np.load(W/(tag+'.npy')))
    assert np.array_equal(equip(np.load(W/'test.npy'),np.random.default_rng(302888).permutation(np.tile([1,2,3,4],512))),np.load(W/'ood.npy'))
    for manifest in ['warm','coach','main']+([]if partial else ['analysis']):
        for line in (W/(manifest+'.sha256')).read_text().splitlines():
            h,path=line.split(maxsplit=1)
            assert sha(path)==h,path
    hashes={};unit={};calls=[]
    with multiprocessing.Pool(8)as proc:
        for a,b,c in proc.map(lock,SEEDS):hashes.update(a);unit.update(b);calls.extend(c)
    print('verified stages',len(hashes),'extra',len(unit),'calls',len(calls),flush=True)
    if partial:return
    exp_h=len(SEEDS)*(1+len(list(jobs())))
    exp_c=len(SEEDS)*len(list(all_calls()))
    assert len(hashes)==exp_h and len(calls)==exp_c,(len(hashes),exp_h,len(calls),exp_c)
    assert (W/'logs/coach.exit').read_text().strip()=='0'
    for phase in ['warm','main']:
        assert (W/f'logs/{phase}.exit').read_text().strip()=='0'
        for g in range(4):assert (W/f'logs/{phase}.{g}.log').read_text().splitlines()[-1].startswith('complete')
    assert (W/'logs/coach.log').read_text().splitlines()[-1].startswith('complete')
    save_json(W/'requests.json',calls)
    rec=dict(stages=hashes,units=unit,deploy={str(s):digest(schedule(s))for s in SEEDS},requests=sha(W/'requests.json'),
        analysis=sha(W/'analysis.sha256'),calls=len(calls),reported=sorted({str(m['model_reported'])for m in calls}),
        test=sha(W/'test.npy'),confirm=sha(W/'confirm.npy'),ood=sha(W/'ood.npy'))
    if (W/'sealed.json').exists():assert rec==load(W/'sealed.json')
    else:save_json(W/'sealed.json',rec)
if __name__=='__main__':verify()
