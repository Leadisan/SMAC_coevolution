from train import *
def test(st,s):
    seal=load(W/'sealed.json');stamp=sha(W/'sealed.json')
    assert seal['analysis']==sha(W.parent/'analysis.sha256')
    for tag,xfile in [('id','test.npy'),('ood','ood.npy')]:
        assert sha(W/xfile)==seal['panels'][tag]
        x=np.load(W/xfile);d=root(s)
        for name,k in ct.config(tag).items():
            out=W/'held'/str(s)/tag/(name+'.json')
            out.parent.mkdir(parents=True,exist_ok=True)
            assert sha(d/(k+'.json'))==seal['stages'][f'{s}/{k}']
            pair=restore(d,k);lib,tac=ct.variant(d,k,name)
            cfg=digest([lib,tac,k]);assert cfg==seal['deploy'][f'{s}/{tag}/{name}']
            f=out.with_suffix('.npz')
            if out.exists():
                h=load(out)
                assert h['stamp']==stamp and h['cfg']==cfg and h['sha']==sha(f)
                continue
            halves=[batch(st,pair,z,lib,420000+100*i,False,tactics=tac)[1]for i,z in enumerate(np.split(x,2))]
            rec={key:np.concatenate([q[key]for q in halves],axis=1) for key in ['states','actions']}
            np.savez_compressed(f,**rec)
            ct.save(out,dict(seed=s,tag=tag,name=name,k=k,cfg=cfg,stamp=stamp,sha=sha(f)))
            print('test',s,tag,name,time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    st=template();i=int(sys.argv[1])
    for s in SEEDS[i::4]:test(st,s)
    print('complete',i,time.time())
