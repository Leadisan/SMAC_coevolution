from train4 import *
import units
def run(st,s,seal):
    dest=W/'held'/str(s)/'extra'
    dest.mkdir(parents=True,exist_ok=True)
    results={}
    for draw,name,lib in units.schedule(s):
        p=units.path(s,draw,name)
        tag=f'{draw}_{name}'
        assert sha(p.with_suffix('.json'))==seal['units'][f'{s}/{tag}']
        assert sha(p.with_suffix('.npz'))==load(p.with_suffix('.json'))['model']
        with np.load(p.with_suffix('.npz'))as z:weights=tuple(j.array(z[k])for k in z.files)
        data=[]
        x=np.load(W/('test.npy'if draw else'confirm.npy'))
        for i,jobs in enumerate(np.split(x,len(x)//B)):
            data.append(batch(st,(weights,None),jobs,lib,950000+20*i,False)[1])
        f=np.concatenate([m['states']for m in data],axis=1)
        a=np.concatenate([m['actions']for m in data],axis=1)
        filename=dest/(tag+'.npz')
        np.savez_compressed(filename,states=f,actions=a)
        results[tag]=dict(file=filename.name,sha=sha(filename),wins=int(f[-1,:,22].sum()))
    save_json(dest/'index.json',dict(seed=s,stamp=sha(W/'sealed.json'),traces=results))
    print(s,len(results),'extra complete',time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    seal=load(W/'sealed.json')
    env=template()
    for s in SEEDS[int(sys.argv[1])::4]:run(env,s,seal)
    print('complete',time.time(),flush=True)
