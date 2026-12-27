"""Execute locked training checkpoints on the disjoint test set."""
from train2 import *
from panels2 import schedule
def run(s,layouts,lock,st):
    d=root(s)
    panel=OUT/'held'/str(s)
    panel.mkdir(exist_ok=True,parents=True)
    model={}
    def get(k):
        if k not in model:model[k]=read_model(d,k)[0]
        return model[k]
    traces={}
    cache={}
    queries=schedule(s)
    assert digest(queries)==load(OUT/'sealed.json')['schedules'][str(s)]
    for name,meta in queries.items():
        k,donor,routes=meta['weights'],meta['local'],meta['routes']
        key=digest(meta)
        if key not in cache:
            w=get(k)
            if donor!=k:
                w=tuple(a.at[3].set(b[3]) for a,b in zip(w,get(donor)))
            data=[roll(st,w,x,deploy(routes,contexts(x)),99000+i)
                  for i,x in enumerate(np.split(layouts,4))]
            e=np.concatenate([q[0] for q in data])
            a=np.concatenate([q[1] for q in data],axis=1)
            fn=panel/(name+'.npz')
            np.savez_compressed(fn,events=e,actions=a)
            cache[key]=dict(file=fn.name,sha=sha(fn),wins=int((e[:,8]<=T).sum()),decision=meta)
        traces[name]=cache[key]
    save_json(panel/'report.json',dict(seed=s,lock=lock,traces=traces))
    print(s,'complete',len(cache),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    lock=sha(OUT/'sealed.json')
    layouts=np.load(OUT/'test.npy')
    assert sha(OUT/'test.npy')==load(OUT/'sealed.json')['test']
    st=template()
    for s in SEEDS[int(sys.argv[1])::4]:
        run(s,layouts,lock,st)
    print('complete',flush=True)
