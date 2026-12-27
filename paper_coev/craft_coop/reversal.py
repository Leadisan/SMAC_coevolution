"""Post hoc diagnostic only. With reward, training scenario, order, test order and steps fixed, which skill is worth training at each team checkpoint?"""
from worker import *
def one_more(st,s,held,dev,training):
    d=seedpath(s)
    pre=load(d/'precommit_choice.json')
    route=pre['plan']
    directory=OUT/'reversal'/str(s)
    directory.mkdir(exist_ok=True,parents=True)
    if (directory/'record.json').exists():return
    store={}
    ledgers={}
    for old in ('base','joint'):
        src=weights(d,old)
        for role in ['as_is']+ROLES:
            k=old+'_'+role
            if role=='as_is':
                w=src
            elif old=='base':
                w,l=train(st,src,s,2,STEPS['specialize'],[role],pre['reward'],route,training)
                ledgers[k]=l
                np.savez(directory/(k+'_weights.npz'),*freeze(w))
            elif role==pre['focus']:
                w=weights(d,'precommit')
            else:
                with np.load(OUT/'panels'/str(s)/(role+'_weights.npz')) as file:
                    w=tuple(j.array(file[z]) for z in file.files)
            if role!='as_is':
                for i,other in enumerate(ROLES):
                    assert any(not np.array_equal(a[i],b[i]) for a,b in zip(w,src))==(role==other)
            vt,va=evaluate(st,w,dev,route,88000001)
            if old=='joint' and role==pre['focus']:
                assert int((vt[:,3]<=10).sum())==load(d/'precommit.json')['dev'][route]['events'][3]
            four=[evaluate(st,w,held[i*B:(i+1)*B],route,92000000+i)for i in range(4)]
            t=np.concatenate([v[0] for v in four])
            a=np.concatenate([v[1]for v in four],1)
            assert np.array_equal((a[:,:,0]==15).any(0),t[:,3]<=T)
            np.savez_compressed(directory/(k+'.npz'),dev_events=vt,dev_actions=va,events=t,actions=a)
            store[k]=dict(dev=int((vt[:,3]<=T).sum()),test=int((t[:,3]<=T).sum()),sha=sha(directory/(k+'.npz')))
            if old=='joint' and role==pre['focus']:
                m=load(OUT/'panels'/str(s)/'report.json')['traces']['precommit_direct']
                assert np.array_equal(a,np.load(OUT/'panels'/str(s)/m['file'])['actions'])
    save_json(directory/'record.json',dict(seed=s,reward=pre['reward'],order=route,rows=store,extra_train=ledgers))
    print(s,[(k,v['test'])for k,v in store.items()],flush=True)
if __name__=='__main__':
    verify()
    assert jax.default_backend()=='gpu'
    st=template()
    for s in SEEDS[int(sys.argv[1])::4]:
        one_more(st,s,np.load(OUT/'test.npy'),np.load(OUT/'dev.npy'),np.load(OUT/'train.npy'))
    print('complete',flush=True)
