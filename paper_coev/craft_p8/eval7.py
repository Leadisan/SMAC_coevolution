"""Blind greedy replay. No updates, access to the coach, or model selection."""
from train7 import *
from panels4 import schedule
from channels import blank,check_tactics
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
        tag=params['tactics']
        assert sealed['stages'][f'{s}/{tag}']==sha(d/(tag+'.json'))
        tac=load(d/(tag+'.json')).get('tactics',blank())
        if params['drop']=='all':tac=blank()
        elif params['drop']:tac[params['drop']]=[]
        check_tactics(lib,tac)
        for i in params['disabled']:lib[i]['gate']='0'
        token=digest([k,lib,tac])
        if token not in cache:
            data=[batch(env,pair,jobs,lib,950000+20*i,False,tactics=tac) for i,jobs in enumerate(np.split(x,len(x)//B))]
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
    env=template()
    for s in SEEDS[int(sys.argv[1])::4]:
        run(s,env,'id',equip(np.load(W/'test.npy'),profile(s)),stamp)
        run(s,env,'ood',np.load(W/'ood.npy'),stamp)
    print('complete',time.time(),flush=True)
