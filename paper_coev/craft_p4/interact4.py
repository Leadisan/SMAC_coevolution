"""Post-hoc 2x2 intervention, all teams. No changes to locked runs or scores."""
from eval4 import *
from verify4 import check_record
from evidence4 import progress
def saved(s,k):
    d=W/'held'/str(s)/'id'
    mark=load(d/'index.json')
    assert mark['stamp']==sha(W/'sealed.json')
    x=mark['traces'][k]
    p=d/x['file']
    assert x['sha']==sha(p)
    f,a=check_record(p,2048)
    return progress(f)[-1].sum(1)
def analyze(s,env):
    d=root(s)
    out=W/'additional'/str(s)
    out.mkdir(parents=True,exist_ok=True)
    old=load(d/'full3.json')['bank']
    pair=restore(d,'full4')
    x=equip(np.load(W/'test.npy'),profile(s))
    def play(name,off,back):
        bank=load(d/'full4.json')['bank']
        if back:
            for a,b in zip(bank,old):a['gate']=b['gate']
        for i in off:bank[i]['gate']='0'
        logs=[batch(env,pair,jobs,bank,950000+20*i,False)[1]for i,jobs in enumerate(np.split(x,2))]
        path=out/(name+'.npz')
        np.savez_compressed(path,**{k:np.concatenate([q[k]for q in logs],1)for k in ['states','actions']})
        return progress(check_record(path,len(x),x)[0])[-1].sum(1)
    allbank=load(d/'full4.json')['bank']
    ix=range(len(old),len(allbank))
    f,n,b,l=[saved(s,k)for k in ['full4','new_off','previous_gate','late4']]
    z=play('neither',ix,True)
    did=(f==5).astype(int)-(n==5)-(b==5)+(z==5)
    r=dict(seed=s,both=int((f==5).sum()),only_gates=int((n==5).sum()),only_new=int((b==5).sum()),neither=int((z==5).sum()),
          interaction_net=int(did.sum()),affected=int((did!=0).sum()),new_saved=int(((f==5)&(n!=5)).sum()),new_lost=int(((n==5)&(f!=5)).sum()))
    skills=[]
    for i in ix:
        alt=play('drop'+str(i),[i],False)
        mask=(f==2)&(l==5)
        skills.append(dict(name=allbank[i]['name'],file='drop'+str(i)+'.npz',wins_omitted=int((alt==5).sum()),
                           saved_by_skill=int(((f==5)&(alt!=5)).sum()),lost_by_skill=int(((alt==5)&(f!=5)).sum()),
                           late_only_mine_stalls=int(mask.sum()),mined_when_omitted=int((alt[mask]>=3).sum()),won_when_omitted=int((alt[mask]==5).sum())))
    save_json(out/'result.json',dict(summary=r,skills=skills,seal=sha(W/'sealed.json')))
    print(s,r,flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    env=template()
    for seed in SEEDS[int(sys.argv[1])::4]:analyze(seed,env)
    print('complete',time.time(),flush=True)
