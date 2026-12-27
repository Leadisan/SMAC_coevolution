"""Training lineage, native events, team ability and input/output audits."""
from programs import *
from panels4 import schedule
from evidence4 import build
from choices import decision
import sys
def check_record(path,n,layout=None):
    with np.load(path) as z:
        f=z['states'].astype(np.int16)
        a=z['actions'].astype(np.int16)
    assert f.shape==(T+1,n,len(NAMES)) and a.shape==(T,n,3)
    assert a.min()>=0 and a.max()<len(ACT)
    if layout is not None:
        assert np.array_equal(f[0,:,:8],layout[:,[0,3,1,2],:2].reshape(n,8))
        assert np.array_equal(f[0,:,40:42],layout[:,4,:2])
        assert np.array_equal(f[0,:,25:28],layout[:,:3,2])
        assert np.array_equal(f[0,:,50] * 2+f[0,:,51]+4*f[0,:,52],layout[:,5,0])
    assert (f[0,:,[18,19,20,21,22,23,24,46,47,48,49,56]]==0).all()
    assert (f[0,:,55]==f[0,:,52]).all()
    assert (f[:,:,17]==(f[:,:,55]>0)).all() and (f[:,:,46]==(f[:,:,56]>0)).all()
    assert (a[f[:-1,:,22]>0]==0).all()
    assert (a[:4,f[0,:,50]>0,1]==0).all()
    assert not (np.isin(a[:,:,2],[1,2,3,4])&(f[:-1,:,54]==0)).any()
    for role,possible in enumerate([[0,1,2,3,4,5,6,7,9,10],[0,1,2,3,4,5,8,10],[0,1,2,3,4,5,6,8,11]]):
        assert np.isin(a[:,:,role],possible).all()
        assert (f[:-1,:,13+role][a[:,:,role]==5]==1).all()
    w,h,m=a.transpose(2,0,1)
    def change(i,v):assert np.array_equal(np.diff(f[:,:,i],axis=0),v),(path,i)
    def pre(cond,*fields):
        for i in fields:assert (f[:-1,:,i][cond]==1).all(),(path,i)
    change(22,w==9)
    pre(w==9,16,17,18)
    change(47,m==11)
    pre(m==11,45,46)
    change(20,(m==5).astype(int)-(m==8))
    pre(m==5,47)
    pre(m==8,20,24)
    change(18,(m==8).astype(int)-(w==9))
    change(21,w==5)
    change(49,h==5)
    change(19,(h==5).astype(int)-np.isin(h,[8,10]))
    change(56,(a==10).sum(2)-(m==11))
    change(55,(w==5).astype(int)+(h==8)-(w==10)-(w==9))
    pre(h==8,19,23)
    pre(h==10,19,48)
    pre(w==10,17,48)
    return f,a
def calls(s,k):
    from upper4 import PROMPT,MODEL,schema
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
    assert len(np.unique(ids))==4096 and not len(np.intersect1d(np.load(W/'train_ids.npy'),ids))
    for tag,x,k in [('pilot',ids[:B],715),('dev',ids[B:2*B],716),('test',ids[2*B:],717)]:
        assert np.array_equal(layouts(x,k),np.load(W/(tag+'.npy')))
    assert np.array_equal(equip(np.load(W/'test.npy'),np.random.default_rng(241888).permutation(np.tile([1,2,4,7],512))),np.load(W/'ood.npy'))
    for manifest in ('before','analysis'):
        if partial and manifest=='analysis':continue
        for line in (W/(manifest+'.sha256')).read_text().splitlines():
            h,path=line.split(maxsplit=1)
            assert sha(path)==h,path
    hashes={}
    deploy={}
    requests=[]
    for s in SEEDS:
        d=root(s)
        panels=[digest(array(s,t).tolist()) for t in range(20)]
        for arm,r in [('base',0)]+[(arm,r)for arm in ARMS for r in range(1,5)]:
            k=key(arm,r)
            if (s,k) in hashes:continue
            if partial and not (d/(k+'.json')).exists():continue
            verify_stage(s,k,arm,r,panels)
            hashes[s,k]=sha(d/(k+'.json'))
        for k in ['open1','open2','open3','open4','full2','full3','full4','late4']:
            if partial and not (d/'plans'/(k+'.json')).exists():continue
            receipt=calls(s,k)
            requests.append(receipt)
            if k.startswith('open') and (d/'open1.npz').exists():
                assert (d/'plans'/(k+'.json')).stat().st_mtime<(d/'open1.npz').stat().st_mtime
        if not partial:deploy[str(s)]=digest(schedule(s))
    print('verified stages',len(hashes),'accepted',len(requests),flush=True)
    if not partial:
        assert len(hashes)==400 and len(requests)==128
        assert not (W/'failed').exists()
        for f in ['main.'+str(i)for i in range(4)]+['plan']:
            assert (W/'logs'/(f+'.log')).read_text().splitlines()[-1].startswith('complete ')
        record=dict(deploy=deploy,model_reported=sorted({str(m['model_reported'])for m in requests}),
           calls=len(requests),model_requested='gpt-6.3-astra',effort='high',
           stages={f'{s}/{k}':v for (s,k),v in hashes.items()},training=sha(W/'before.sha256'),analysis=sha(W/'analysis.sha256'),
           test=sha(W/'test.npy'),ood=sha(W/'ood.npy'))
        if (W/'sealed.json').exists():assert load(W/'sealed.json')==record
        else:save_json(W/'sealed.json',record)
if __name__=='__main__':verify('--partial' in sys.argv)
