from play import *
from paper_coev.protocol import digest
def held(s):
    stamp=sha(Z/'sealed.json')
    seal=read(Z/'sealed.json')
    assert seal['analysis']==sha(Z/'analysis.sha256') and digest([panel(i)for i in range(3810000,3810000+TEST)])==seal['test']
    vec=SubprocSMACVecEnv(N,base_seed=s*100)
    try:
        for a in ARMS+['base']:
            k=key(a,3)if a!='base'else 'base'
            p=path(s)/(k+'.json')
            out=Z/'held'/str(s)/(a+'.json')
            assert seal['stages'][f'{s}/{k}']==sha(p)
            row=read(p)
            assert row['ck']==sha(ck(s) if k=='base' else path(s)/(k+'.pt'))
            if out.exists():
                assert read(out)['stamp']==stamp
                continue
            eps=evaluate(vec,s,k,row['bank'],3810000,TEST)
            save(out,dict(seed=s,variant=a,k=k,stamp=stamp,episodes=eps))
    finally:vec.close()
if __name__=='__main__':held(SEEDS[int(sys.argv[1])])
