"""Iron relay. Unmodified craftax_step, controlled opening and primitive masks."""
from native import *
from engine import init_plots
from common4 import *
CRAFT_PARAMS=P.replace(mob_despawn_distance=0)
def peaceful(st,ac,k):return craftax_step(k,st,ac,CRAFT_PARAMS,S)[0]
def miner_table(x):
    return CENTERS[2]+j.where(x[2,:2]>=0,-1,1)
def reset(st,x):
    s=init_plots(st,x[:3])
    tar=j.stack([CENTERS[0]+x[3,:2],CENTERS[0]+x[4,:2],CENTERS[2]+x[2,:2],miner_table(x)])
    m=s.map.at[0,tar[:,0],tar[:,1]].set(j.array([5,12,9,11]))
    inv=s.inventory.replace(wood=j.array([x[5,0]//4,0,0]),stone=j.array([1,0,1]),coal=j.array([1,0,0]))
    return s.replace(map=m,inventory=inv)
def observe(s,x):
    pos=s.player_position
    tar=(j.concatenate([CENTERS,CENTERS[:1]])+x[:4,:2])[j.array([0,3,1,2])]
    r=j.array([0,0,1,2])
    dif=tar-pos[r]
    du=CENTERS[0]+x[4,:2]-pos[0]
    db=miner_table(x)-pos[2]
    bench=(abs(db)<=1).all()
    delta=j.abs(dif)
    gap=j.maximum(j.maximum(delta[0],abs(du))-1,0).sum()
    dist=delta.sum(-1).at[0].set(gap)
    near=gap==0
    heading=c.DIRECTIONS[s.player_direction]
    faces=(dif==heading[r]).all(1)
    wq,fwq,mq=s.inventory.wood
    wood,fw,mw=s.inventory.wood>0
    iron=s.inventory.iron[0]>0
    mi=s.inventory.iron[2]>0
    pick=s.inventory.pickaxe[2]>=2
    win=s.inventory.sword[0]>=3
    cut=s.map[0,tar[1,0],tar[1,1]]!=5
    fc=s.map[0,tar[2,0],tar[2,1]]!=5
    wants=(s.request_duration[0]>0)&(s.request_type[0]==j.array([45,47]))
    req=(s.request_duration[2]>0)&(s.request_type[2]==45)
    adjacent=pos[:,None]+c.DIRECTIONS[None,1:5]
    blocked=s.map[0,adjacent[:,:,0],adjacent[:,:,1]]==c.BlockType.WALL.value
    code=x[5,0]
    slowF,slowM,reserve=(code&2)>0,(code&1)>0,code>=4
    ready=(~slowF)|(s.timestep>=4)
    mobile=~(slowM&pick&(s.timestep%3==2))
    info=j.concatenate([dif.ravel(),dist,faces,j.array([near,wood,iron,fw,mi,cut,win]),wants,s.player_direction,blocked.ravel(),
        du,db,j.array([j.maximum(abs(db)-1,0).sum(),bench,mw,pick,req,fc,slowF,slowM,reserve,ready,mobile,wq,mq])]).astype(j.int16)
    need=~(mw|pick)
    recipient=req&need
    productive=j.array([True,~fc&ready,~mi&~iron&mobile])
    harvest=faces[1:]&j.array([~cut,~fc&ready,~mi&~iron&pick])
    legal=j.concatenate([j.ones((3,1),bool),j.tile(productive[:,None],(1,4)),harvest[:,None],
       j.array([[~wood&~wants[0],~iron&~wants[1],False,wood&iron&near,wood&recipient,False],
                [False,False,wants[0]&fw&~wood,False,fw&recipient,False],
                [need&~req,False,wants[1]&mi&~iron,False,False,mw&~pick&bench]])],axis=1)
    return info,legal.at[:,1:].set(legal[:,1:]&~win)
@jax.jit
def begin(st,x):
    s=jax.vmap(reset,(None,0))(st,x)
    return s,jax.vmap(observe)(s,x)
@jax.jit
def advance(states,x,choices,key):
    ac=j.array(NATIVE)[choices]
    s=jax.vmap(peaceful)(states,ac,rand.split(key,B))
    return s,jax.vmap(observe)(s,x)
def smoke(g):
    assert jax.default_backend()=='gpu'
    x=equip(np.load(W/'pilot.npy'),0)
    st=template()
    x[:,:3,:2]=[-1,0]
    x[:,4,:2]=[-1,1]
    x[:,3,:2]=[1,0]
    x[:,:3,2]=[4,3,3]
    x[:,:,3]=0
    s,(f,m)=begin(st,x)
    for n,a in enumerate([[5,5,6],[7,10,0],[0,0,11],[0,0,5],[0,0,8],[9,0,0]]):
        print(g,n,a,np.asarray(f)[0],np.asarray(m)[0],flush=True)
        assert np.asarray(m)[:,range(3),a].all()
        s,(f,m)=advance(s,x,np.tile(np.int32(a),(B,1)),KEY(n))
    assert (np.asarray(f)[:,22]==1).all()
    print('complete',flush=True)
if __name__=='__main__':smoke(int(sys.argv[1]))
