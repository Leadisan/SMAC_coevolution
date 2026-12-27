from play import *
import contract as ct
from paper_coev.protocol import digest
def test(vec,s):
    seal=read(Z/'sealed.json');stamp=sha(Z/'sealed.json')
    assert seal['analysis']==sha(Z.parent/'analysis.sha256')
    for tag,begin,n in [('id',IDFIRST,TEST),('ood',SHIFT,OOD)]:
        assert seal['panels'][tag]==digest([panel(j) for j in range(begin,begin+n)])
        for name,k in ct.config(tag).items():
            out=Z/'held'/str(s)/tag/(name+'.json')
            assert sha(path(s)/(k+'.json'))==seal['stages'][f'{s}/{k}']
            assert sha(path(s)/(k+'.pt'))==read(path(s)/(k+'.json'))['ck']
            lib,tac=ct.variant(path(s),k,name)
            cfg=digest([lib,tac,k]);assert cfg==seal['deploy'][f'{s}/{tag}/{name}']
            if out.exists():
                assert read(out)['stamp']==stamp and read(out)['cfg']==cfg
                continue
            print('test',s,tag,name,flush=True)
            episodes=evaluate(vec,s,k,lib,tac,begin,n,collect_profiles=False)
            save(out,dict(seed=s,tag=tag,name=name,k=k,cfg=cfg,stamp=stamp,episodes=episodes))
if __name__=='__main__':
    assert device.type=='cuda'
    i=int(sys.argv[1]);vec=StrictVec(N,base_seed=SEEDS[i]*100)
    try:
        for s in SEEDS[i::9]:test(vec,s)
    finally:vec.close()
    print('complete',i,time.time())
