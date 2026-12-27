"""Blind greedy replay. No updates, access to the coach, or model selection."""
from train4 import *
from panels4 import schedule
def run(s,env,panel,x,stamp):
    d=root(s)
    target=W/'held'/str(s)/panel
    target.mkdir(parents=True,exist_ok=True)
    dest=target/'index.json'
    if dest.exists():
        assert load(dest)['stamp']==stamp
        return
    sealed=load(W/'sealed.json')
    configs=schedule(s)
    assert digest(configs)==sealed['deploy'][str(s)]
    cache={}
    results={}
    models={}
    for name,params in configs[panel].items():
        k=params['model']
        assert sealed['stages'][f'{s}/{k}']==sha(d/(k+'.json'))
        if k not in models:models[k]=restore(d,k)
        pair=models[k]
        lib=load(d/(k+'.json'))['bank']
        if params['older_gates']:
            old=load(d/(params['older_gates']+'.json'))['bank']
            for item,orig in zip(lib,old):
                assert item['features']==orig['features'] and item['name']==orig['name']
                item['gate']=orig['gate']
        for i in params['disabled']:lib[i]['gate']='0'
        token=digest([k,lib])
        if token not in cache:
            data=[batch(env,pair,jobs,lib,950000+20*i,False) for i,jobs in enumerate(np.split(x,len(x)//B))]
            f=np.concatenate([m[1]['states'] for m in data],axis=1)
            a=np.concatenate([m[1]['actions'] for m in data],axis=1)
            assert f.shape==(T+1,len(x),len(NAMES))
            filename=target/(name+'.npz')
            np.savez_compressed(filename,states=f,actions=a)
            cache[token]=dict(file=filename.name,sha=sha(filename),wins=int(f[-1,:,22].sum()))
        results[name]=dict(**cache[token],decision=params)
    save_json(dest,dict(seed=s,panel=panel,stamp=stamp,traces=results))
    print(s,panel,len(cache),'panels complete',time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    stamp=sha(W/'sealed.json')
    assert load(W/'sealed.json')['test']==sha(W/'test.npy')
    assert load(W/'sealed.json')['ood']==sha(W/'ood.npy')
    assert load(W/'sealed.json')['confirm']==sha(W/'confirm.npy')
    env=template()
    for s in SEEDS[int(sys.argv[1])::4]:
        run(s,env,'id',equip(np.load(W/'test.npy'),profile(s)),stamp)
        run(s,env,'ood',np.load(W/'ood.npy'),stamp)
        run(s,env,'confirm',np.load(W/'confirm.npy'),stamp)
    print('complete',time.time(),flush=True)
