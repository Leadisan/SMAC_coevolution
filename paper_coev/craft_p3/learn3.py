from world3 import *
from programs import *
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
    team=j.concatenate([f[...,8:12]/7,f[...,12:25],j.ones_like(f[...,0:1])*t[...,None]/T],-1)
    return j.concatenate([rel(r),rel(local),dirs,f[...,28:].reshape((*f.shape[:-1],3,4)),
            j.broadcast_to(team[...,None,:],(*r.shape[:-1],team.shape[-1]))],-1)
def init(s):
    k1,k2,k3=rand.split(KEY(s),3)
    w=(rand.normal(k1,(3,46,H))*.19,j.zeros((3,H)),rand.normal(k2,(3,H,10))*.014,
       j.zeros((3,10)),rand.normal(k3,(3,H))*.05,j.zeros((3,9,16)))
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
    z=j.concatenate([j.ones_like(h[...,:1]),h[...,:8]],axis=-1)
    weights=j.einsum('...ri,rik->...rk',z,head)
    extra=j.einsum('...rk,...rak->...ra',weights,basis)
    scores=j.where(legal,shared+extra,-1e8)
    return scores,j.einsum('...rh,rh->...r',h,v)
@jax.jit
def pick(w,f,legal,bases,k,active,t):
    x=inputs(f,j.full((B,),t))
    logits,_=net(w,x,bases,legal)
    return j.where(active,rand.categorical(k,logits),logits.argmax(-1))
def base_reward(f,n,a):
    # Local potential progress, first harvest/transfer, readiness, actual team success.
    fw,ms=(n[:,19]>f[:,19]),(n[:,20]>f[:,20])
    gotw,gots=(n[:,17]>f[:,17]),(n[:,18]>f[:,18])
    sword=(n[:,22]>f[:,22])
    res=np.stack([.30*(f[:,8]-n[:,8])+.24*(n[:,16]-f[:,16])+.85*gotw+.85*gots,
        .34*(f[:,10]-n[:,10])+.26*(n[:,14]-f[:,14])+1.1*fw+.75*(gotw&(a[:,1]==8)),
        .34*(f[:,11]-n[:,11])+.26*(n[:,15]-f[:,15])+1.1*ms+.75*(gots&(a[:,2]==8))],1)
    return (res+2.5*sword[:,None]-.025*(f[:,22]==0)[:,None]).astype(np.float32)
def batch(st,pair,x,bank,k,training,bonus=True):
    w=pair[0]
    s,(obs,legal)=begin(st,x)
    f=np.asarray(obs)
    start=vars_at(f,'i_')
    assert len(NAMES)==f.shape[1]
    prev=np.zeros((B,3),np.int32)
    hist=[f]
    acts=[];features=[];masks=[];rewards=[]
    tally=np.zeros((len(bank),5),float)
    for t in range(T):
        d=settings(f,t,start,prev)
        bs,g=basis(bank,d,B)
        assert bs.shape[-1]==w[-1].shape[-1]
        a=pick(w,obs,legal,bs,KEY(k+1000000+t),j.array(training),j.array(t))
        m=np.asarray(legal)
        s,(obs,legal)=advance(s,x,a,KEY(k+t))
        a=np.asarray(a)
        assert np.take_along_axis(m,a[...,None],-1).all()
        nf=np.asarray(obs)
        if bank:
            extra,paid,hit=credit(bank,d,g,a,nf)
            startj=0
            for i,v in enumerate(bank):
                endj=startj+len(v['features'])
                sub=bs[...,startj:endj]
                variable=(np.where(m[...,None],sub,-2).max(2)>np.where(m[...,None],sub,2).min(2)).any(-1)
                active=g[i]&(m.sum(2)>1)
                tally[i]+=[active.sum(),variable.sum(),(active&hit[i]).sum(),(active&(paid[i]!=0)).sum(),(active*paid[i]).sum()]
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
    rec=dict(states=hist.astype(np.int8),actions=acts.astype(np.int8))
    entry=dict(wins=int(hist[-1,:,22].sum()),usage=tally.tolist())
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
def pilot(g):
    assert jax.default_backend()=='gpu'
    st=template()
    w=init(7100+g)
    dev=np.load(W/'pilot.npy')
    bank=[]
    for i in range(33):
        if i%4==0:
            _,r,e=batch(st,w,dev,bank,70080,False)
            print('pilot',g,i,e['wins'],(r['states'][:,:,16:23].max(0).sum(0)),np.bincount(r['actions'][:,:,0].ravel(),minlength=10),flush=True)
        if i==32:break
        w,r,e=batch(st,w,array(7100+g,i),bank,80000+i*20,True)
        if i%4==0:print('train',i,e['wins'],e['exposure'],flush=True)
    print('complete',flush=True)
if __name__=='__main__':pilot(int(sys.argv[1]))
