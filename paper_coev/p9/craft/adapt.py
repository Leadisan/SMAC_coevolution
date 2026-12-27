from world4 import *
from craft_rules import *
import optax,time
opt=optax.adam(.005,eps=1e-5)
H=64
def inputs(f,t):
    f=f.astype(j.float32)
    dif=f[...,:8].reshape((*f.shape[:-1],4,2))
    pick=j.array([0,2,3])
    r=dif[...,pick,:]
    local=dif[...,j.array([1,2,3]),:]
    w=f[...,25:28].astype(j.int32)
    dirs=c.DIRECTIONS[w]
    def rel(x):
        return j.concatenate([x/4,j.sign(x),abs(x)/4,x==0,(abs(x).sum(-1)==1)[...,None],
                              (dirs==x).all(-1)[...,None],(abs(x).max(-1)<=1)[...,None]],-1)
    team=j.concatenate([f[...,8:12]/7,f[...,12:25],f[...,44:45]/7,f[...,45:],j.ones_like(f[...,0:1])*t[...,None]/T],-1)
    return j.concatenate([rel(r),rel(local),rel(j.stack([f[...,40:42],dif[...,2,:],f[...,42:44]],-2)),dirs,f[...,28:40].reshape((*f.shape[:-1],3,4)),
            j.broadcast_to(team[...,None,:],(*r.shape[:-1],team.shape[-1]))],-1)
def init(s):
    k1,k2,k3=rand.split(KEY(s),3)
    w=(rand.normal(k1,(3,70,H))*.19,j.zeros((3,H)),rand.normal(k2,(3,H,len(ACT)))*.014,
       j.zeros((3,len(ACT))),rand.normal(k3,(3,H))*.05,j.zeros((3,9,16)))
    return w,opt.init(w)
def resize(pair,bank):
    k=padded(bank)
    def grow(a):
        if a.ndim==3 and a.shape[:2]==(3,9) and a.shape[-1]<k:
            return j.pad(a,((0,0),(0,0),(0,k-a.shape[-1])))
        return a
    return jax.tree_util.tree_map(grow,pair)
def net(w,x,basis,legal):
    a,b,d,e,v,head=w
    h=j.tanh(j.einsum('...ri,rih->...rh',x,a)+b)
    shared=j.einsum('...rh,rha->...ra',h,d)+e
    z=j.concatenate([j.ones_like(h[...,:1]),jax.lax.stop_gradient(h[...,:8])],axis=-1)
    weights=1.5*j.tanh(j.einsum('...ri,rik->...rk',z,head))
    extra=j.einsum('...rk,...rak->...ra',weights,basis[...,:-1])+basis[...,-1]
    scores=j.where(legal,shared+extra,-1e8)
    return scores,j.einsum('...rh,rh->...r',h,v)
@jax.jit
def pick(w,f,legal,bases,k,active,t):
    x=inputs(f,j.full((B,),t))
    logits,_=net(w,x,bases,legal)
    return j.where(active,rand.categorical(k,logits),logits.argmax(-1))
@jax.jit
def profile_logits(w,f,legal,bases,t):
    x=inputs(f,j.full((B,),t))
    h=j.tanh(j.einsum('...ri,rih->...rh',x,w[0])+w[1])
    z=j.concatenate([j.ones_like(h[...,:1]),h[...,:8]],axis=-1)
    coef=1.5*j.tanh(j.einsum('...ri,rik->...rk',z,w[-1]))
    return net(w,x,bases,legal)[0],coef
def base_reward(f,n,a):
    # All arms receive the same local potentials and milestones.
    got=(n[:,46]>f[:,46])
    made=(n[:,47]>f[:,47])
    mined=n[:,20]>f[:,20]
    iron=n[:,18]>f[:,18]
    won=n[:,22]>f[:,22]
    chopped=n[:,21]>f[:,21]
    w=.24*(f[:,8]-n[:,8])+.25*(n[:,16]-f[:,16])+.85*chopped+.7*(n[:,17]>f[:,17])+.8*iron+.55*(a[:,0]==10)
    forest=.32*(f[:,10]-n[:,10])+.23*(n[:,14]-f[:,14])+1.0*(n[:,49]>f[:,49])+.9*((a[:,1]==8)|(a[:,1]==10))
    miner=.8*got+.9*made+1.0*mined+.8*iron+.35*(f[:,44]-n[:,44])*(1-f[:,47])
    miner+=f[:,47]*(1-f[:,20])*(1-f[:,18])*(.35*(f[:,11]-n[:,11])+.22*(n[:,15]-f[:,15]))
    return (np.stack([w,forest,miner],1)+(2.5*won+.25*made+.25*mined-.02)[:,None]).astype(np.float32)
def batch(st,pair,x,bank,k,training,bonus=True,tactics=None,sampling=False):
    w=pair[0]
    s,(obs,legal)=begin(st,x)
    f=np.asarray(obs)
    start=vars_at(f,'i_')
    assert len(NAMES)==f.shape[1]
    prev=np.zeros((B,3),np.int32)
    hist=[f]
    acts=[];features=[];masks=[];rewards=[]
    tally=np.zeros((len(bank),5),float)
    arrays=np.zeros((len(bank),3,9))
    for t in range(T):
        d=settings(f,t,start,prev)
        bs,g=deploy(bank,tactics or blank(),d,B)
        assert bs.shape[-1]-1==w[-1].shape[-1]
        a=pick(w,obs,legal,bs,KEY(k+1000000+t),j.array(training or sampling),j.array(t))
        m=np.asarray(legal)
        s,(obs,legal)=advance(s,x,a,KEY(k+t))
        a=np.asarray(a)
        assert np.take_along_axis(m,a[...,None],-1).all()
        nf=np.asarray(obs)
        if bank and (training or k==301010):
            extra,paid,hit=credit(bank,d,g,a,nf)
            if not training:
                logits,coef=map(np.asarray,profile_logits(w,f,m,bs,j.array(t)))
                assert np.array_equal(logits.argmax(2),a)
            startj=0
            for i,v in enumerate(bank):
                endj=startj+len(v['features'])
                sub=bs[...,startj:endj]
                variable=(np.where(m[...,None],sub,-2).max(2)>np.where(m[...,None],sub,2).min(2)).any(-1)
                active=g[i]&(m.sum(2)>1)
                tally[i]+=[active.sum(),variable.sum(),(active&hit[i]).sum(),(active&(paid[i]!=0)).sum(),(active*paid[i]).sum()]
                if not training:
                    contrib=(coef[:,:,None,startj:endj]*sub).sum(-1)
                    selected=np.take_along_axis(contrib,a[...,None],2)[...,0]
                    flip=(logits-contrib).argmax(2)!=a
                    for ix,ex in enumerate([variable,flip,selected*variable]):
                        arrays[i,:,ix]+=ex.sum(0)
                    for j0,actid in enumerate([0,5,10]):
                        ok=m[:,:,actid]&variable
                        arrays[i,:,3+2*j0]+=(ok*contrib[:,:,actid]).sum(0)
                        arrays[i,:,4+2*j0]+=ok.sum(0)
                startj=endj
        else:extra=0
        if training:
            rewards.append((base_reward(f,nf,a)+(extra*.6 if bonus else 0))*(1-f[:,22:23]))
            features.append(bs);masks.append(m)
        acts.append(a)
        hist.append(nf)
        f=nf
        prev=a
    hist=np.stack(hist)
    acts=np.stack(acts)
    assert np.array_equal(hist[-1,:,22]>0,(acts[:,:,0]==9).any(0))
    assert ((hist[1:,:,22]-hist[:-1,:,22])==(acts[:,:,0]==9)).all()
    assert ((acts[:,:,0]!=9)|((hist[:-1,:,16:19]>0).all(-1))).all()
    assert np.array_equal(np.diff(hist[:,:,47],axis=0),acts[:,:,2]==11)
    assert np.array_equal(np.diff(hist[:,:,18]+hist[:,:,22],axis=0),acts[:,:,2]==8)
    assert np.array_equal(np.diff(hist[:,:,20]+hist[:,:,18]+hist[:,:,22],axis=0),acts[:,:,2]==5)
    assert np.array_equal(np.diff(hist[:,:,56],axis=0),(acts==10).sum(-1)-(acts[:,:,2]==11))
    rec=dict(states=hist.astype(np.int8),actions=acts.astype(np.int8))
    entry=dict(wins=int(hist[-1,:,22].sum()),usage=tally.tolist())
    if not training and k==301010:
        prof={}
        for i,pr in enumerate(arrays):
            prof[bank[i]['name']]={}
            for name,w0 in zip(['W','F','M'],pr):
                prof[bank[i]['name']][name]=dict(steps=int(w0[0]),flips=int(w0[1]),chosen=round(float(w0[2]/max(w0[0],1)),3),
                     **{nm:round(float(w0[z]/max(w0[z+1],1)),3)for nm,z in zip(['wait','do','giveM'],[3,5,7])})
        entry['profiles']=prof
    if training:
        (pair,loss,exposure)=update(*pair,hist[:-1],np.stack(features),np.stack(masks),acts,np.stack(rewards))
        delta=np.linalg.norm((np.asarray(pair[0][2])-np.asarray(w[2])).reshape(3,-1),axis=1)
        assert np.isfinite(loss).all()and (np.asarray(exposure)>0).all() and (delta>0).all()
        entry.update(loss=np.asarray(loss).tolist(),actor_delta=delta.tolist(),exposure=np.asarray(exposure).tolist())
    return pair,rec,entry
@jax.jit
def update(w,state,f,features,legal,a,r):
    x=inputs(f,j.broadcast_to(j.arange(T)[:,None],(T,B)))
    logits,v=net(w,x,features,legal)
    mask=(legal.sum(-1)>1).astype(j.float32)
    ct=mask.sum((0,1))
    def gather(lp):return j.take_along_axis(lp,a[...,None],-1)[...,0]
    old=gather(jax.nn.log_softmax(logits))
    def step(c,y):
        b,nextv=c
        rew,val=y
        z=rew+.985*nextv-val+.94*b
        return (z,val),z
    _,adv=jax.lax.scan(step,(j.zeros_like(v[0]),j.zeros_like(v[0])),(r,v),reverse=True)
    ret=adv+v
    adv=adv-(adv*mask).sum((0,1))/ct
    adv=adv/j.sqrt((mask*adv**2).sum((0,1))/ct+1e-6)
    def loss(w):
        logits,value=net(w,x,features,legal)
        lp=jax.nn.log_softmax(logits)
        ratios=j.exp(gather(lp)-old)
        clipped=j.minimum(ratios*adv,ratios.clip(.8,1.2)*adv)
        entropy=-(j.exp(lp)*lp).sum(-1)
        return ((-clipped-.015*entropy)*mask/ct+.12*(value-ret)**2/(B*T)).sum()
    def epoch(c,_):
        w,state=c
        cost,grads=jax.value_and_grad(loss)(w)
        u,state=opt.update(grads,state,w)
        return (optax.apply_updates(w,u),state),cost
    pair,cost=jax.lax.scan(epoch,(w,state),None,length=5)
    return pair,cost,ct
