from native import *
from engine import init_plots,obs,predict,gather
import optax
from data2 import *
opt=optax.adam(.006,eps=1e-5)
def init_model(seed):
    a,b,d=rand.split(KEY(seed),3)
    def mat(k,i,h,s):return rand.normal(k,(4,i,h))*s/(i**.5)
    return (mat(a,17,48,1.4),j.zeros((4,48)),mat(b,48,5,.12),j.zeros((4,5)),mat(d,48,1,.50))
def reset(st,rows):
    state=init_plots(st,rows[:3])
    tree=CENTERS[0]+rows[3,:2]
    return state.replace(map=state.map.at[0,tree[0],tree[1]].set(c.BlockType.TREE.value))
def inputs(s,targets):
    x,dist,face,done=obs(s,targets[:3])
    dx=targets[3]-s.player_position[0]
    l=abs(dx).sum()
    dr=c.DIRECTIONS[s.player_direction[0]]
    f=(dx==dr).all()
    extra=j.concatenate([dx/4.,j.sign(dx),abs(dx)/4.,dx==0,dr,j.array([l==1,f,abs(dx).max()<=1]),x[0,-4:]])
    adj=s.player_position[:,None]+c.DIRECTIONS[None,1:5]
    # For table navigation a standing tree is also a solid obstacle.
    x=x.at[0,-4:].set(j.maximum(x[0,-4:],s.map[0,adj[0,:,0],adj[0,:,1]]==5))
    local=s.map[0,targets[3,0],targets[3,1]]!=5
    return (j.concatenate([x,extra[None]]),j.append(dist,l),j.append(face,f),j.append(done,local))
def tick(w,route,train,s,tar,rkey,akey,t):
    x,dist,face,done=inputs(s,tar)
    logs,v=predict(w,x)
    chosen=j.where(train,rand.categorical(akey,logs),logs.argmax(-1))
    made=s.inventory.sword[0]>=2
    wood=s.inventory.wood[0]>0
    rock=s.inventory.stone[0]>0
    mode,limit=route[0],route[1]
    use_local=(mode>=2)&(t<limit)&(~wood)
    wood_prior=(mode%2==1)^(t>=limit)
    kind=j.where(rock | (~wood & wood_prior),45,46)
    # l opens by requesting ore; if it has arrived, keep gathering locally until timeout.
    request=(~(wood&rock))&(~(use_local&(mode==2)&rock))&((s.request_duration[0]==0)|(s.request_type[0]!=kind))
    pending=(s.request_duration[0]>0)&(s.request_type[0]==j.array([0,45,46]))
    supply=~done[1:3]&(~j.array([wood,rock]))
    act=j.array([(~use_local)&(~request)&(~done[0]),supply[0],supply[1],use_local&(~request)])
    act=act&(~made)&s.player_alive[j.array([0,1,2,0])]
    walk=j.where(chosen[0]==4,0,chosen[0]+1)
    # Native DO also dismantles the crafting table. Keep it intact under all arms.
    chop=j.where((chosen[3]==4)&face[0],0,chosen[3]+1)
    aw=j.where(request,kind,j.where(use_local,chop,j.where(~done[0],walk,j.where(wood&rock,15,0))))
    give=pending[1:]&done[1:3]&(~j.array([wood,rock]))
    ap=j.where(supply,chosen[1:3]+1,j.where(give,52,0))
    actions=j.where(made,0,j.concatenate([aw[None],ap]))
    z=transition(s,actions,rkey)
    _,dn,fn,ok=inputs(z,tar)
    # Reaching the table while passing through on a wood run is not completing the table option.
    gain=ok&~done&act
    sword=z.inventory.sword[0]>=2
    newW=z.inventory.wood[0]>0
    newS=z.inventory.stone[0]>0
    sendW=(actions[1]==52)&newW&~wood
    sendS=(actions[2]==52)&newS&~rock
    win=sword&~made
    passed=j.array([win,sendW,sendS,gain[3]])
    ev=j.concatenate([ok,j.array([sendW,sendS,newW,newS,sword,act[3],newW&newS&ok[0],request])])
    raw=j.stack([(dist-dn)*act,(fn.astype(float)-face)*j.array([0,1,1,1])*act,gain,passed,j.broadcast_to(win,(4,)),act],-1)
    return z,(x,chosen,jax.nn.log_softmax(logs),v,act,raw,ev,actions)
@jax.jit
def sim(st,w,x,plans,training,rkey,akey):
    tar=j.concatenate([CENTERS,CENTERS[:1]],0)+x[:,:,:2]
    def step(states,t):
        ks=rand.split(rand.fold_in(rkey,t),B)
        ac=rand.split(rand.fold_in(akey,t),B)
        return jax.vmap(tick,(None,0,None,0,0,0,0,None))(w,plans,training,states,tar,ks,ac,t)
    return jax.lax.scan(step,jax.vmap(reset,(None,0))(st,x),j.arange(T))[1]

@jax.jit
def update(w,state,tr,weights,bonus,deadlines):
    x,a,lp,v,act,raw,ev,acs=tr
    # Signed event rewards, only paid for real occurrences. Success of the team always shared.
    r=raw@j.array([.45,.30,1.,.30,.60,-.04])
    r+=((raw*bonus).sum(-1))*(j.arange(T)[:,None,None]<deadlines)
    mask=act*weights
    n=j.maximum(1,mask.sum((0,1)))
    def back(c,inputs):
        gae,vn=c
        r,val=inputs
        z=r+.985*vn-val+.94*gae
        return (z,val),z
    _,adv=jax.lax.scan(back,(j.zeros_like(v[0]),j.zeros_like(v[0])),(r,v),reverse=True)
    ret=adv+v
    mean=(mask*adv).sum((0,1))/n
    adv=(adv-mean)/j.sqrt((mask*(adv-mean)**2).sum((0,1))/n+1e-6)
    def loss(w):
        logits,val=predict(w,x)
        log=jax.nn.log_softmax(logits)
        ratio=j.exp(gather(log-lp,a))
        actor=-j.minimum(ratio*adv,ratio.clip(.8,1.2)*adv)
        entropy=-(log*j.exp(log)).sum(-1)
        return ((actor-.012*entropy)*mask/n+.15*(ret-val)**2/(B*T)).sum()
    def epoch(carry,_):
        w,state=carry
        cost,g=jax.value_and_grad(loss)(w)
        u,state=opt.update(g,state,w)
        return (optax.apply_updates(w,u),state),cost
    return jax.lax.scan(epoch,(w,state),None,length=5)
def code(plan):
    return ['swlr'.index(plan[0]),int(plan[1:])]
def deploy(routes,ctx):
    return np.array([code(p) for p in routes],np.int32)[ctx]
def times(tr):
    ev=np.asarray(tr[-2])
    return np.where(ev.any(0),ev.argmax(0)+1,T+1).astype(np.int8)
def rates(e):return np.round((e<=T).mean(0)*100,2).tolist()
def blank():
    return (np.ones((B,4),np.float32),np.zeros((B,4,6),np.float32),np.full((B,4),10,np.int32))
def debug(g):
    print(jax.devices(),flush=True)
    assert jax.default_backend()=='gpu'
    st=template()
    w=init_model(g+1021)
    os=opt.init(w)
    x=np.load(OUT/'confirm.npy')
    from data2 import array
    for i in range(15):
        if i in (0,2,4,6,8,10,12,14):
            r=sim(st,w,x,deploy(BASE,np.arange(B)%8),j.array(False),KEY(608),KEY(99))
            print(g,'eval',i,rates(times(r)),flush=True)
        if i==14:break
        r=sim(st,w,array(101+g,i),deploy(BASE,np.arange(B)%8),j.array(True),KEY(1773+i),KEY(1999+i))
        (w,os),cst=update(w,os,r,*blank())
        print(i,'steps',np.asarray(r[4]).sum((0,1)),float(cst[-1]),flush=True)
    for p in BASE:
        r=sim(st,w,x,deploy([p],np.zeros(B,int)),j.array(False),KEY(608),KEY(99))
        print('plan',p,rates(times(r)),flush=True)
if __name__=='__main__':debug(int(sys.argv[1]))
