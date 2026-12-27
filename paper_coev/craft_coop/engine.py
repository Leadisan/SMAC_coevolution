"""Controlled, one-table cooperative sword task. Uses the authors' entire native tick."""
from native import *
import optax
import functools
B=1024
T=10
ROLES=['table','timber','quarry']
PLANS=['stone_first','wood_first','stone_cycle','wood_cycle','table_stone','table_wood']
# Plan id 0/1 request then approach; 2/3 timed switch after 5 ticks; 4/5 approach first.
def obs(s,target):
    rel=target-s.player_position
    delta=j.abs(rel)
    dr=c.DIRECTIONS[s.player_direction]
    facing=(rel==dr).all(-1)
    near=delta.max(-1)<=1
    length=delta.sum(-1)
    x=j.concatenate([rel/4.,j.sign(rel),delta/4.,(rel==0),dr,(length==1)[:,None],facing[:,None],near[:,None]],-1)
    neighbors=s.player_position[:,None,:]+c.DIRECTIONS[None,1:5,:]
    wall=s.map[0,neighbors[:,:,0],neighbors[:,:,1]]==c.BlockType.WALL.value
    x=j.concatenate([x,wall],-1)
    dist=length.at[0].set(j.maximum(0,delta[0]-1).sum())
    met=j.array([near[0],s.inventory.wood[1]>0,s.inventory.stone[2]>0])
    return x,dist,facing,met

def network(k):
    keys=rand.split(k,3)
    def mat(i,a,b,scale):
        return rand.normal(keys[i],(3,a,b))*scale/(a**.5)
    return (mat(0,17,48,1.4), j.zeros((3,48)),mat(1,48,5,0.12),j.zeros((3,5)),mat(2,48,1,0.5))
def predict(w,x):
    a,b,d,e,v=w
    h=j.tanh(j.einsum('...ai,aij->...aj',x,a)+b)
    return j.einsum('...ai,aij->...aj',h,d)+e,j.einsum('...ai,aij->...aj',h,v)[...,0]

def step_one(w,plan,active,s,target,rng,key,t):
    x,dist,facing,done=obs(s,target)
    logs,values=predict(w,x)
    chosen=j.where(active,rand.categorical(key,logs),logs.argmax(-1))
    ready=s.inventory.sword[0]>=2
    haveW=s.inventory.wood[0]>0
    haveS=s.inventory.stone[0]>0
    first_is_wood=(plan%2)==1
    cycle=(plan//2)==1
    prefer_wood=first_is_wood ^ (cycle & (t>=5) & (t<10))
    kind=j.where(haveS | (~haveW & prefer_wood),45,46)
    # Execute the old request, transfer and craft options with native actions.
    request=(~(haveW&haveS)) & ((plan<4) | done[0]) & ((s.request_duration[0]==0)|(s.request_type[0]!=kind))
    move_w=(~done[0]) & (~request)
    aw=j.where(request,kind,j.where(move_w,chosen[0]+1,j.where(haveW&haveS,15,0)))
    pending=(s.request_duration[0]>0)&(s.request_type[0]==j.array([0,45,46]))
    work=(~done)&(~j.array([False,haveW,haveS]))
    acting=work.at[0].set(move_w)&(~ready)&s.player_alive
    actions=j.where(acting,chosen+1,j.where(pending&done,52,0)).at[0].set(aw)
    actions=j.where(ready,0,actions)
    z=transition(s,actions,rng)
    _,next_dist,next_face,obtained=obs(z,target)
    gain=obtained&~done
    got=j.array([z.inventory.sword[0]>=2,z.inventory.wood[0]>0,z.inventory.stone[0]>0])
    passed=got&(~j.array([ready,haveW,haveS]))
    event=j.concatenate([obtained,got,j.array([request,pending[1],pending[2]])])
    raw=j.stack([dist-next_dist,(next_face.astype(float)-facing)*j.array([0,1,1]),gain,passed,j.broadcast_to(passed[0],(3,)),acting],axis=1)
    return z,(x,chosen,jax.nn.log_softmax(logs),values,acting,raw,event,actions)

def init_plots(st,rows):
    off=rows[:,:2]
    s=init_env(st,off,rows[:,2])
    axis=j.argmax(j.abs(off),axis=1)
    loc=CENTERS+jax.nn.one_hot(axis,2,dtype=j.int32)*j.sign(off)
    # One intervening wall on a subset of the straight approaches, visible to the mover.
    put=(rows[:,3]>0)&(j.abs(off).max(-1)>=2)
    old=s.map[0,loc[:,0],loc[:,1]]
    return s.replace(map=s.map.at[0,loc[:,0],loc[:,1]].set(j.where(put,c.BlockType.WALL.value,old)))

@jax.jit
def rollout(st,w,scenarios,plan,active,rng,choice_key):
    target=CENTERS+scenarios[:,:,:2]
    states=jax.vmap(init_plots,(None,0))(st,scenarios)
    def body(states,t):
        r=rand.split(rand.fold_in(rng,t),B)
        ck=rand.split(rand.fold_in(choice_key,t),B)
        return jax.vmap(step_one,(None,0,None,0,0,0,0,None))(w,plan,active,states,target,r,ck,t)
    return jax.lax.scan(body,states,j.arange(T))[1]

opt=optax.adam(0.006,eps=1e-5)
def gather(lp,a):
    return j.take_along_axis(lp,a[...,None],axis=-1)[...,0]
@jax.jit
def update(w,optimizer,traj,train,coeff):
    x,a,old,v,role_active,raw,ev,ac=traj
    r=raw@coeff
    mask=role_active*train[None,None,:]
    n=j.maximum(1,mask.sum((0,1)))
    def backward(carry,inputs):
        adv,vnext=carry
        reward,value=inputs
        td=reward+0.985*vnext-value
        return (td+0.94*adv,value),td+0.94*adv
    _,adv=jax.lax.scan(backward,(j.zeros_like(v[0]),j.zeros_like(v[0])),(r,v),reverse=True)
    ret=adv+v
    mean=(mask*adv).sum((0,1))/n
    sigma=j.sqrt(((adv-mean)**2*mask).sum((0,1))/n+1e-6)
    advantage=(adv-mean)/sigma
    def loss(w):
        logits,value=predict(w,x)
        lp=jax.nn.log_softmax(logits)
        ratio=j.exp(gather(lp-old,a))
        actor=-j.minimum(ratio*advantage,ratio.clip(.8,1.2)*advantage)
        ent=-(lp*j.exp(lp)).sum(-1)
        per=(actor-.012*ent)*mask/n
        critic=.15*((ret-value)**2)*train/(T*B)
        return (per+critic).sum()
    def epoch(carry,_):
        w,optimizer=carry
        cost,grad=jax.value_and_grad(loss)(w)
        u,optimizer=opt.update(grad,optimizer,w)
        return (optax.apply_updates(w,u),optimizer),cost
    return jax.lax.scan(epoch,(w,optimizer),None,length=5)

def make_batch(seed,n=B):
    # Separate pilot seed streams.
    rng=np.random.default_rng(seed)
    options=np.array([(i,k) for i in range(-4,5) for k in range(-4,5) if 1<=abs(i)+abs(k)<=7],np.int32)
    i=rng.integers(len(options),size=(n,3))
    dirs=rng.integers(1,5,size=(n,3,1))
    return np.concatenate([options[i],dirs,rng.integers(0,2,(n,3,1))],-1).astype(np.int32)

def record(traj):
    ev,actions=map(np.asarray,traj[-2:])
    ever=ev.any(0)
    steps=np.where(ever,ev.argmax(0)+1,T+1)
    return steps,actions
def summary(traj):
    t,actions=record(traj)
    return (t[:,:6]<=T).sum(0).tolist()
DEFAULT=j.array([.45,.30,1.,.3,.6,-.04])
def pilot(index):
    print('GPU',jax.devices(),flush=True)
    assert jax.default_backend()=='gpu'
    st=template()
    w=network(KEY(index+500))
    flags=j.ones(3,dtype=bool)
    slots=opt.init(w)
    t0=clock()
    for i in range(41):
        if i in (0,2,4,6,8,10,12,16,20,24,32,40):
            tr=rollout(st,w,make_batch(88),j.arange(B)%6,~flags,KEY(77),KEY(78))
            print(index,'eval',i,summary(tr),round(clock()-t0,2),flush=True)
        if i==40:break
        tr=rollout(st,w,make_batch(16000+i+index*100),j.arange(B)%6,flags,KEY(i+111),KEY(i+index*100))
        (w,slots),loss=update(w,slots,tr,flags,DEFAULT)
        if i%4==0:print('cost',np.asarray(loss)[-1],flush=True)
if __name__=='__main__':pilot(int(sys.argv[1]))
