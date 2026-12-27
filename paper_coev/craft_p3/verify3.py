"""Check the causal order, every executed decision, actual actor updates and disjoint panels."""
from programs import *
from panels3 import schedule
from isolate3 import ablation as decision, AUX
from evidence3 import build
from collections import Counter
import sys
def check_record(path,n):
    with np.load(path)as z:
        f=z['states'].astype(np.int16)
        a=z['actions'].astype(np.int16)
    assert f.shape==(11,n,len(NAMES)) and a.shape==(10,n,3)
    assert a.min()>=0 and a.max()<10 and not (a[:,:,1:]==9).any()
    assert (f[0,:,17:25]==0).all()
    crafted=a[:,:,0]==9
    assert np.array_equal(np.diff(f[:,:,22],axis=0),crafted)
    assert (f[:-1,:,16:19][crafted]==1).all()
    assert (a[f[:-1,:,22]>0]==0).all()
    assert not ((a[:,:,0]==8)|(a[:,:,1:]==6).any(-1)|(a[:,:,1:]==7).any(-1)).any()
    for role,field in enumerate([13,14,15]):
        assert (f[:-1,:,field][a[:,:,role]==5]==1).all()
    for j in (1,2):
        send=a[:,:,j]==8
        for idx in (18+j,22+j):assert (f[:-1,:,idx][send]==1).all()
        assert (f[1:,:,16+j][send]==1).all()
    assert (f[1:,:,21][a[:,:,0]==5]==1).all()
    return f,a
def calls(s,k):
    from upper3 import PROMPT,MODEL,schema
    d=root(s)
    p=d/'calls'/k
    acc=load(p/'accepted.json')
    folder=p/acc['attempt']
    meta=load(folder/'result.json')
    payload=build(s,k[:-1],int(k[-1]))
    assert digest(payload)==acc['payload_sha']
    prompt=PROMPT+json.dumps(payload,sort_keys=True,separators=(',',':'))
    raw=(folder/'prompt.txt').read_text()
    assert raw==prompt or raw.startswith(prompt+'\nPrevious output did not pass syntax validation:')
    assert load(folder/'schema.json')==schema
    assert acc['answer']==load(folder/'response.json')==load(d/'plans'/(k+'.json'))
    assert meta==acc['receipt'] and meta['model_requested']==MODEL and meta['effort']=='high'
    assert meta['model_reported'] in [None,MODEL] and meta['returncode']==0 and meta['status']=='complete'
    assert meta['events_sha256']==sha(folder/'events.jsonl') and meta['prompt_sha256']==sha(folder/'prompt.txt')
    assert meta['response_sha256']==digest(acc['answer'])
    prev=key(k[:-1],0 if k.startswith('open') else int(k[-1])-1)
    assert (d/(prev+'.json')).stat().st_mtime<meta['started_unix']
    if (d/(k+'.npz')).exists():assert (d/'plans'/(k+'.json')).stat().st_mtime<(d/(k+'.npz')).stat().st_mtime
    return meta
def verify_stage(s,k,arm,r,panels):
    d=root(s)
    q=load(d/(k+'.json'))
    prev=key(arm,r-1)if r else None
    p=load(d/(prev+'.json')) if r else {}
    assert q['parent']==prev and q['origin']==p.get('model')
    if r<5:
        expected=decision(s,arm,r,p.get('bank',[]))
        assert q['plan']==expected and extend(p.get('bank',[]),expected)==q['bank']
        assert q['lastsha']==sha(d/(k+'_last.npz'))
        last,_=check_record(d/(k+'_last.npz'),B)
        assert last[-1,:,22].sum()==q['ledger'][-1]['wins']
    else:assert q['bank']==p['bank']
    validate(q['bank'])
    assert sha(d/(k+'.npz'))==q['model']and sha(d/(k+'_dev.npz'))==q['devsha']
    f,_=check_record(d/(k+'_dev.npz'),B)
    assert int(f[-1,:,22].sum())==q['dev']['wins']
    ts=list(steps(r))if r<5 else list(range(16,32))
    assert len(q['ledger'])==len(ts)
    for v,t in zip(q['ledger'],ts):
        assert v['batch']==t and v['steps']==B*T and v['rng']==s*1000+t*20
        assert v['panel']==panels[t] and min(v['exposure'])>0 and min(v['actor_delta'])>0
        assert len(v['loss'])==5 and np.isfinite(v['loss']).all()
    with np.load(d/(k+'.npz')) as trained:
        assert np.isfinite(trained['arr_5']).all()
        assert trained['arr_5'].shape[-1]==padded(q['bank'])
        assert not trained['arr_5'][:,:,dim(q['bank']):].any()
        if arm=='pay':assert not trained['arr_5'].any()
        if prev:
            with np.load(d/(prev+'.npz'))as older:
                assert (np.abs(trained['arr_2']-older['arr_2']).sum((1,2))>0).all()
                if r<5:
                    delta=trained['arr_5'].copy()
                    delta[:,:,:older['arr_5'].shape[-1]]-=older['arr_5']
                    assert np.allclose(np.linalg.norm(delta,axis=(0,1))[:dim(q['bank'])],q['skill_change'])
def verify(partial=False):
    ids=np.load(W/'eval_ids.npy')
    assert len(np.unique(ids))==6144 and not len(np.intersect1d(np.load(W/'train_ids.npy'),ids))
    for tag,x,k in [('pilot',ids[:B],451),('dev',ids[B:2*B],452),('test',ids[2*B:],453)]:
        assert np.array_equal(sample(x,k),np.load(W/(tag+'.npy')))
    for manifest in ('before','planner','long','mechanisms'):
        for line in (W/(manifest+'.sha256')).read_text().splitlines():
            h,path=line.split(maxsplit=1)
            assert sha(path)==h,path
    num=Counter()
    hashes={}
    requested=[]
    for s in SEEDS:
        d=root(s)
        panels=[digest(array(s,t).tolist()) for t in range(32)]
        seen=set()
        for arm in (['ppo','stats','stats0'] if partial else ARMS+AUX):
            budget=0
            for r in range(5 if arm in AUX else 6):
                k=key(arm,r) if r<5 else arm+'_b32'
                if k not in seen:
                    verify_stage(s,k,arm,r,panels)
                    seen.add(k)
                q=load(d/(k+'.json'))
                budget+=sum(v['steps']for v in q['ledger'])
                if r in [4,5]:assert budget==(163840 if r==4 else 327680)
        num['checkpoints']+=len(seen)
        if partial:continue
        for k in ['open1','open2','open3','open4','full2','full3','full4','late4']:
            m=calls(s,k)
            requested.append(m)
            num['accepted']+=1
        for p in d.rglob('*'):
            if p.is_file():hashes[str(p.relative_to(W))]=sha(p)
    print('verified',dict(num),flush=True)
    if partial:return
    assert max((root(s)/'plans/open4.json').stat().st_mtime for s in SEEDS)<min((root(s)/'open1.npz').stat().st_mtime for s in SEEDS)
    attempts=[load(p)for p in W.glob('23*/calls/*/try_*/result.json')]
    log=dict(attempts=len(attempts),accepted=len(requested),reported=dict(Counter(str(m['model_reported'])for m in requested)),
        seconds_median=float(np.median([m['elapsed_seconds']for m in requested])),
        tokens={a:sum((m.get('usage')or{}).get(a,0)for m in attempts)for a in ['input_tokens','output_tokens']})
    src=list(V.glob('*.py'))+list(V.glob('*.sh'))+list(W.glob('*.sha256'))+list((V.parent/'craft_coop/MA-Craftax/craftax/craftax_coop').rglob('*.py'))
    lock=dict(stats=dict(num),calls=log,source={str(k.relative_to(V.parent)):sha(k)for k in src},files=hashes,
        test=sha(W/'test.npy'),deploy={str(s):digest(schedule(s))for s in SEEDS})
    dest=W/'sealed.json'
    if dest.exists():assert load(dest)==lock
    else:save_json(dest,lock)
    print('sealed',sha(dest),log,flush=True)
if __name__=='__main__':verify('partial' in sys.argv)
