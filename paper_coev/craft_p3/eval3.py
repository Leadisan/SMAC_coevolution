from train3 import *
from panels3 import schedule
def run(s,env,x,stamp):
    d=root(s)
    target=W/'held'/str(s)
    target.mkdir(parents=True,exist_ok=True)
    dest=target/'index.json'
    if dest.exists():
        assert load(dest)['stamp']==stamp
        return
    configs=schedule(s)
    assert digest(configs)==load(W/'sealed.json')['deploy'][str(s)]
    cache={}
    panel={}
    models={}
    for name,params in configs.items():
        k=params['model']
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
            data=[batch(env,pair,jobs,lib,950000+20*i,False) for i,jobs in enumerate(np.split(x,4))]
            f=np.concatenate([m[1]['states'] for m in data],axis=1)
            a=np.concatenate([m[1]['actions'] for m in data],axis=1)
            assert f.shape==(T+1,len(x),len(NAMES))
            usage=np.asarray([m[2]['usage'] for m in data]).sum(0)
            filename=target/(name+'.npz')
            np.savez_compressed(filename,states=f,actions=a)
            cache[token]=dict(file=filename.name,sha=sha(filename),wins=int(f[-1,:,22].sum()),usage=usage.tolist())
        panel[name]=dict(**cache[token],decision=params)
    save_json(dest,dict(seed=s,stamp=stamp,traces=panel))
    print(s,len(cache),'panels complete',time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    stamp=sha(W/'sealed.json')
    assert load(W/'sealed.json')['test']==sha(W/'test.npy')
    x=np.load(W/'test.npy')
    env=template()
    for s in SEEDS[int(sys.argv[1])::4]:run(s,env,x,stamp)
    print('complete',time.time(),flush=True)
