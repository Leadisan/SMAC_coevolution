"""Three actors choose native primitives from the state before each step."""
from native import *
from sim import reset
from common3 import *
NAMES=('ty tx ly lx fy fx my mx dt dl df dm faceT faceL faceF faceM near wood stone fw ms cut win reqW reqS '
       'wdir fdir mdir wleft wright wup wdown fleft fright fup fdown mleft mright mup mdown').split()
def observe(s,x):
    pos=s.player_position
    tar=j.concatenate([CENTERS,CENTERS[:1]])+x[:,:2]
    r=j.array([0,0,1,2])
    tar=tar[j.array([0,3,1,2])]
    dif=tar-pos[r]
    delta=j.abs(dif)
    dist=delta.sum(-1).at[0].set(j.maximum(delta[0]-1,0).sum())
    near=dist[0]==0
    heading=c.DIRECTIONS[s.player_direction]
    faces=(dif==heading[r]).all(1)
    wood=s.inventory.wood[0]>0
    stone=s.inventory.stone[0]>0
    fw=s.inventory.wood[1]>0
    ms=s.inventory.stone[2]>0
    win=s.inventory.sword[0]>=2
    cut=s.map[0,tar[1,0],tar[1,1]]!=5
    wants=(s.request_duration[0]>0)&(s.request_type[0]==j.array([45,46]))
    adjacent=pos[:,None]+c.DIRECTIONS[None,1:5]
    blocked=s.map[0,adjacent[:,:,0],adjacent[:,:,1]]==c.BlockType.WALL.value
    info=j.concatenate([dif.ravel(),dist,faces,j.array([near,wood,stone,fw,ms,cut,win]),wants,s.player_direction,blocked.ravel()]).astype(j.int16)
    # A masked action has no useful native effect on this task. Moving into resources turns the player.
    productive=j.array([True,~wood&~fw,~stone&~ms])
    harvest=faces[1:]&j.array([~cut&~wood,~fw&~wood,~ms&~stone])
    legal=j.concatenate([j.ones((3,1),bool),j.tile(productive[:,None],(1,4)),harvest[:,None],
       j.array([[~wood&~wants[0],~stone&~wants[1],False,wood&stone&near],
                [False,False,wants[0]&fw&~wood,False],[False,False,wants[1]&ms&~stone,False]])],axis=1)
    return info,legal.at[:,1:].set(legal[:,1:]&~win)
@jax.jit
def begin(st,x):
    s=jax.vmap(reset,(None,0))(st,x)
    return s,jax.vmap(observe)(s,x)
@jax.jit
def advance(states,x,choices,key):
    ac=j.array(NATIVE)[choices]
    s=jax.vmap(transition)(states,ac,rand.split(key,B))
    return s,jax.vmap(observe)(s,x)
def smoke(g):
    assert jax.default_backend()=='gpu'
    x=np.load(W/'pilot.npy')
    st=template()
    # Adjacent table and both producers, warrior will request ore then wood.
    x[:,:3,:2]=[-1,0]
    x[:,3,:2]=[1,1]
    x[:,:3,2]=3
    s,(f,m)=begin(st,x)
    for n,a in enumerate([[7,5,5],[6,0,8],[0,8,0],[9,0,0]]):
        assert np.asarray(m)[:,range(3),a].all()
        s,(f,m)=advance(s,x,np.tile(np.int32(a),(B,1)),KEY(n))
        print(g,n,np.asarray(f)[0,:25],flush=True)
    assert (np.asarray(f)[:,22]==1).all()
    print('complete',flush=True)
if __name__=='__main__':smoke(int(sys.argv[1]))
