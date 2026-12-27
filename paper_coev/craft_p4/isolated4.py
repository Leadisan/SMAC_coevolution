"""Additional specificity check, omit individual new skills with OLD gates as well."""
from interact4 import *
def run_one(env,s):
    d=root(s)
    out=W/'additional'/str(s)
    old=load(d/'full3.json')['bank']
    pair=restore(d,'full4')
    x=equip(np.load(W/'test.npy'),profile(s))
    record=load(out/'result.json')
    start=record['summary']['only_new']
    results=[]
    for i,item in enumerate(record['skills'],len(old)):
        bank=load(d/'full4.json')['bank']
        assert bank[i]['name']==item['name']
        for a,b in zip(bank,old):a['gate']=b['gate']
        bank[i]['gate']='0'
        logs=[batch(env,pair,jobs,bank,950000+20*n,False)[1]for n,jobs in enumerate(np.split(x,2))]
        path=out/('old_gate_'+item['file'])
        np.savez_compressed(path,**{k:np.concatenate([q[k]for q in logs],1)for k in ['states','actions']})
        hit=int(check_record(path,len(x),x)[0][-1,:,22].sum())
        results.append(dict(seed=s,name=item['name'],old_disabled=hit,old_enabled=start,old_contribution=start-hit,
             updated_disabled=item['wins_omitted'],updated_enabled=record['summary']['both'],
             updated_contribution=record['summary']['both']-item['wins_omitted']))
    save_json(out/'individual.json',dict(seal=sha(W/'sealed.json'),skills=results))
    print(s,len(results),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    env=template()
    for s in SEEDS[int(sys.argv[1])::4]:run_one(env,s)
    print('complete',time.time(),flush=True)
