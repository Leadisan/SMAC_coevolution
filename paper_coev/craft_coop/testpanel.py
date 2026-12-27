"""Post-seal primary and mechanism contrasts. Diagnostics cannot affect any main weights."""
from worker import *
from verify import verify_stage
from collections import Counter
def fingerprint(w):
    import hashlib
    return hashlib.sha256(b''.join([np.asarray(x).tobytes() for x in w])).hexdigest()
def splice(focus_w,peer_w,idx):
    return tuple(a.at[idx].set(b[idx]) for a,b in zip(peer_w,focus_w))
def test(st,s,held,dev,training):
    d=seedpath(s)
    out=OUT/'panels'/str(s)
    out.mkdir(parents=True,exist_ok=True)
    lock=load(OUT/'sealed.json')
    assert sha(OUT/'design.json')==lock['design']
    for k,h in lock['testing'].items():assert sha(M/k)==h
    for k,h in lock['hashes'].items():
        if k.startswith(d.name+'/'):assert sha(OUT/k)==h
    if (out/'report.json').exists():return
    labels=['base','joint','precommit','feedback','uniform']
    models={k:weights(d,k) for k in labels}
    selected={k:load(d/(k+'.json'))['chosen'] for k in labels}
    programs={k:load(d/('r1.json' if k=='joint' else k+'_choice.json')) for k in ['precommit','feedback','joint']}
    cache={}
    desc={}
    def add(label,w,plan):
        sig=(fingerprint(w),plan)
        if sig not in cache:
            records=[evaluate(st,w,held[i*B:(i+1)*B],plan,92000000+i) for i in range(4)]
            ev=np.concatenate([r[0] for r in records],axis=0)
            actions=np.concatenate([r[1] for r in records],axis=1)
            assert ((ev[:,3]>T)|(ev[:,[0,1,2,4,5]].max(1)<ev[:,3])).all()
            assert ((ev[:,3]>T)|(actions[(ev[:,3]-1).clip(0,T-1),np.arange(4*B),0]==15)).all()
            np.savez_compressed(out/(label+'.npz'),events=ev,actions=actions)
            cache[sig]=dict(file=label+'.npz',sha=sha(out/(label+'.npz')),fingerprint=sig[0],
                            plan=plan,wins=int((ev[:,3]<=T).sum()),n=len(ev))
        desc[label]=cache[sig]
    for k in labels:add(k,models[k],selected[k])
    # Same weights, rewire the old request options before/after the joint update.
    for k in ['joint','precommit','feedback']:
        for m in ['base','joint']:
            add(m+'_route_'+k,models[m],programs[k]['plan'])
    for k in ['precommit','feedback']:
        add(k+'_direct',models[k],programs[k]['plan'])
        add(k+'_parent',models['joint'],selected[k])
        add(k+'_joint_tactic',models[k],selected['joint'])
    # Change only the two partners. Compare the focal upgrade vs its immediate parent.
    role=ROLES.index(programs['feedback']['focus'])
    for k in ['joint','feedback']:
        add(k+'_old_peers',splice(models[k],models['base'],role),selected['feedback'])
    # Repeat each unchosen focus at fixed precommit schedule & reward, at the same PPO budget.
    spec=programs['precommit']
    diagnostics={}
    for r in ROLES:
        if r==spec['focus']:
            desc['alt_'+r]=desc['precommit']
            continue
        w,ledger=train(st,models['joint'],s,2,STEPS['specialize'],[r],spec['reward'],spec['plan'],training)
        np.savez(out/(r+'_weights.npz'),*freeze(w))
        scores={p:summary_from_steps(evaluate(st,w,dev,p,88000001)[0]) for p in PLANS}
        best=max(PLANS,key=lambda p:scores[p])
        diagnostics[r]=dict(ledger=ledger,dev=scores,chosen=best)
        add('alt_'+r,w,best)
        if all(programs['feedback'][k]==spec[k] for k in ('plan','reward')) and programs['feedback']['focus']==r:
            assert fingerprint(w)==fingerprint(models['feedback'])
    desc['role_only']=desc['alt_'+programs['feedback']['focus']]
    save_json(out/'report.json',dict(seed=s,lock=sha(OUT/'sealed.json'),traces=desc,extra_runs=diagnostics))
    print(s,'unique',len(cache),{m:desc[m]['wins'] for m in labels+['role_only']},flush=True)
def summary_from_steps(t):
    return int((t[:,3]<=T).sum())
if __name__=='__main__':
    verify()
    assert jax.default_backend()=='gpu'
    st=template()
    for s in SEEDS[int(sys.argv[1])::4]:
        test(st,s,np.load(OUT/'test.npy'),np.load(OUT/'dev.npy'),np.load(OUT/'train.npy'))
    print('complete',flush=True)
