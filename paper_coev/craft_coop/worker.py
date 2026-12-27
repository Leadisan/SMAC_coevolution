from engine import *
from common import *
from split import cases
import time

def freeze(w):
    return tuple(np.asarray(x) for x in w)
def train(st,w,seed,stage,n,roles,reward,plan,training):
    flags=j.array([r in roles for r in ROLES])
    assert bool(flags.any())
    optstate=opt.init(w)
    old=freeze(w)
    ledger=[]
    for i in range(n):
        bseed=seed*1000+100*stage+i
        idx=np.random.default_rng(bseed).choice(training,B,replace=False)
        data=cases(idx,bseed+40000000)
        plans=j.arange(B)%6 if plan=='mixed' else j.full((B,),PLANS.index(plan),j.int32)
        tr=rollout(st,w,data,plans,flags,KEY(bseed+100000000),KEY(bseed+200000000))
        (w,optstate),loss=update(w,optstate,tr,flags,j.array(REWARDS[reward]))
        assert np.isfinite(np.asarray(loss)).all()
        ledger.append(dict(batch=bseed,rows=B,steps=B*T,updates=5,active_steps=(np.asarray(tr[4]).sum((0,1))*np.asarray(flags)).tolist(),cost=np.asarray(loss).tolist(),events=summary(tr)))
    for pos,r in enumerate(ROLES):
        changed=any(not np.array_equal(a[pos],b[pos]) for a,b in zip(old,freeze(w)))
        assert changed==(r in roles)
    return w,ledger

def evaluate(st,w,caseset,plan,rng):
    return record(rollout(st,w,caseset,j.full((B,),PLANS.index(plan),j.int32),j.zeros(3,bool),KEY(rng),KEY(1234)))

def card(times,dev):
    occurred=times<=T
    win=occurred[:,3]
    assert np.all(~win|occurred[:,[0,1,2,4,5]].all(1))
    def diag(m):
        return [int(x) for x in occurred[m,:6].sum(0)]
    blocked=(dev[:,:,3]>0)&(np.abs(dev[:,:,:2]).max(-1)>=2)
    return dict(events=diag(slice(None)),by_tick6=(times[:,:6]<=6).sum(0).tolist(),
        missing_only=[int((~occurred[:,i]&occurred[:,(i+1)%3]&occurred[:,(i+2)%3]).sum()) for i in range(3)],
        wall_fail=[int((blocked[:,i]&~occurred[:,i]).sum()) for i in range(3)],
        missed_transfer=[int((occurred[:,i]&~occurred[:,i+3]).sum()) for i in (1,2)],
        both_materials_no_sword=int((occurred[:,4]&occurred[:,5]&~win).sum()))

def save_stage(d,name,st,w,dev,ledger,spec):
    d.mkdir(exist_ok=True,parents=True)
    path=d/(name+'.npz')
    np.savez(path,*freeze(w))
    results={}
    records={}
    for plan in PLANS:
        t,a=evaluate(st,w,dev,plan,88000001)
        results[plan]=card(t,dev)
        records[plan+'_time']=t
        records[plan+'_act']=a
    np.savez_compressed(d/(name+'_dev.npz'),**records)
    chosen=max(PLANS,key=lambda p:results[p]['events'][3])
    row=dict(spec=spec,ledger=ledger,model_sha=sha(path),dev=results,chosen=chosen)
    save_json(d/(name+'.json'),row)
    print(d.name,name,spec,chosen,results[chosen]['events'],flush=True)

def weights(d,name):
    assert sha(d/(name+'.npz'))==load(d/(name+'.json'))['model_sha']
    with np.load(d/(name+'.npz')) as f:return tuple(j.array(f[k]) for k in f.files)
def one(st,s,name,dev,training):
    d=seedpath(s)
    if (d/(name+'.json')).exists():
        weights(d,name)
        return
    spec=dict(reward='balanced',plan='mixed',roles=ROLES)
    if name=='base':
        w=network(KEY(s))
        stage=0
    elif name=='joint':
        w=weights(d,'base')
        stage=1
        choice=load(d/'r1.json')
        spec.update(reward=choice['reward'],plan=choice['plan'])
    elif name=='uniform':
        w=weights(d,'base')
        w,l=train(st,w,s,1,STEPS['joint'],**spec,training=training)
        w,l2=train(st,w,s,2,STEPS['specialize'],**spec,training=training)
        return save_stage(d,name,st,w,dev,l+l2,spec)
    else:
        w=weights(d,'joint')
        stage=2
        choice=load(d/(name+'_choice.json'))
        spec.update(reward=choice['reward'],plan=choice['plan'],roles=[choice['focus']])
        spec['roles']=list(spec['roles'])
    w,l=train(st,w,s,stage,list(STEPS.values())[stage],**spec,training=training)
    save_stage(d,name,st,w,dev,l,spec)

if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    print('GPU',jax.devices(),time.time(),flush=True)
    if (OUT/'design.json').exists():verify()
    dev=np.load(OUT/'dev.npy')
    training=np.load(OUT/'train.npy')
    grp=int(sys.argv[1])
    st=template()
    for name in sys.argv[2:]:
        for s in SEEDS[grp::4]:
            one(st,s,name,dev,training)
    print('complete',time.time(),flush=True)
