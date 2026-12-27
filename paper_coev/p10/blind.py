"""All switches change feature scores, retaining the same policy, head shape and tactical offsets."""
from pairs import *
def config(s,name):
    d=path(s)
    if name not in ('minusP','minusPD'):
        return case(s,name)
    k='BB'
    row=read(d/'BB.json');cfg=read(d/'B.plan.json')
    names=([cfg['predecessor']] if cfg['predecessor'] else [])
    if name=='minusPD':names+=[v['name']for v in cfg['invent']]
    return k,row['bank'],off(row['tactics'],names)

def test(vec,s):
    d=path(s);dest=Z/'held'/str(s);dest.mkdir(exist_ok=True)
    seal=read(Z/'sealed.json');stamp=sha(Z/'sealed.json')
    assert seal['tests']==digest([panel(k)for k in range(IDFIRST,IDFIRST+TEST)])
    for name in TESTS:
        k,bank,tac=config(s,name);code=digest([k,bank,tac])
        assert seal['deployment'][f'{s}/{name}']==code
        assert seal['stages'][f'{s}/{k}']==sha(d/(k+'.json'))
        assert read(d/(k+'.json'))['ck']==sha(d/(k+'.pt'))
        file=dest/(name+'.json');f=dest/(name+'.npz')
        if file.exists():
            r=read(file)
            assert stamp==r['stamp'] and code==r['cfg'] and r['state']==sha(f)
            continue
        states=[]
        def observe(o,av,prev,tick,lead,j,live,act,eps):
            assert np.take_along_axis(av[live],act[live,:,None],-1).all()
            states.append(dict(o=o[live],av=av[live].astype('int8'),prev=prev[live].astype('int8'),t=np.full(len(live),tick,'i'),
                        lead=lead[live],ep=np.asarray(live,'i')+j,act=act[live].astype('int8')))
        eps=evaluate(vec,s,k,bank,tac,IDFIRST,TEST,collect_profiles=False,observe=observe)
        np.savez_compressed(f,**{key:np.concatenate([v[key]for v in states])for key in states[0]})
        save(file,dict(s=s,k=k,name=name,stamp=stamp,cfg=code,state=sha(f),episodes=eps))
        print('tested',s,name,time.time(),flush=True)
if __name__=='__main__':
    assert device.type=='cuda'
    i=int(sys.argv[1]);vec=StrictVec(N,base_seed=580000+i*100)
    try:
        for s in SEEDS[i::9]:test(vec,s)
    finally:vec.close()
    print('complete',i,time.time())
