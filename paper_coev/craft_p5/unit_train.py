from train4 import *
from units import *
def run(st,team):
    cold=restore(root(team),'base')
    for draw,name,lib in schedule(team):
        p=path(team,draw,name)
        p.parent.mkdir(exist_ok=True,parents=True)
        if p.with_suffix('.json').exists():continue
        pair=resize(cold,lib)
        ledger=[]
        for t in steps(1):
            obs,k=controls(team,draw,t)
            prior=pair
            pair,_,entry=batch(st,pair,obs,lib,k,True)
            pair=jax.tree_util.tree_map(lambda a,b:a.at[2].set(b[2]) if a.ndim and a.shape[0]==3 else a,pair,prior)
            entry['miner_delta_discarded']=entry['actor_delta'][2]
            entry['actor_delta'][2]=0.
            ledger.append(dict(**entry,rng=k,panel=digest(obs.tolist())))
        np.savez(p.with_suffix('.npz'),*map(np.asarray,pair[0]))
        save_json(p.with_suffix('.json'),dict(model=sha(p.with_suffix('.npz')),bank=lib,ledger=ledger))
        print(team,draw,name,time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    print(jax.devices(),time.time(),flush=True)
    env=template()
    pending=PAIRS[int(sys.argv[1])::4]
    while pending:
        for p in pending.copy():
            if (root(p)/'plans/units.json').exists() and all((root(i)/'plans/rank.json').exists() for i in [p,p+100]):
                for s in (p,p+100):run(env,s)
                pending.remove(p)
        time.sleep(2)
    print('complete',time.time(),flush=True)
