"""Official Craftax-Coop transition, no pixel renderer or asset pickle required."""
import sys,types
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
from jax import random as rand
from time import perf_counter as clock
src=Path(__file__).resolve().parent/'MA-Craftax/craftax/craftax_coop/constants.py'
c=types.ModuleType('craftax_coop.constants')
c.__file__=str(src)
sys.modules[c.__name__]=c
exec(compile(src.read_text().split('if os.path.exists(TEXTURE_CACHE_FILE)')[0],str(src),'exec'),c.__dict__)
from craftax_coop.game_logic import craftax_step
from craftax_coop.craftax_state import EnvParams,StaticEnvParams
from craftax_coop.world_gen.world_gen import generate_world
P=EnvParams()
S=StaticEnvParams()
KEY=rand.PRNGKey
# Three compact separate plots. No modification of any transition function.
CENTERS=j.array([[12,12],[12,35],[35,24]],j.int32)
def template():
    s=jax.jit(lambda k: generate_world(k,P,S))(KEY(6611))
    ii,jj=j.indices(S.map_size)
    d=j.abs(j.stack([ii,jj],-1)[:,:,None,:]-CENTERS).max(-1).min(-1)
    m=j.where(d<=4,c.BlockType.GRASS.value,c.BlockType.WALL.value)
    return s.replace(map=s.map.at[0].set(m),item_map=s.item_map.at[0].set(0),
        player_position=CENTERS, inventory=s.inventory.replace(pickaxe=j.array([0,0,1])))
def init_env(s,offsets,dirs):
    tar=CENTERS+offsets
    return s.replace(map=s.map.at[0,tar[:,0],tar[:,1]].set(j.array([11,5,4])),
                     player_direction=dirs)
def transition(s,actions,k):
    return craftax_step(k,s,actions,P,S)[0]
if __name__=='__main__':
    print('backend',jax.devices(),flush=True)
    st=template()
    print('world',st.player_specialization,st.map.shape,st.inventory.pickaxe,flush=True)
    st=init_env(st,j.array([[-1,0]]*3),j.array([3,3,3]))
    seq=j.array([[46,5,5],[45,0,52],[0,52,0],[15,0,0]])
    def test(s,k):
        def f(state,pair):
            a,rng=pair
            z=transition(state,a,rng)
            return z,j.stack([z.inventory.wood,z.inventory.stone,z.inventory.sword])
        return jax.lax.scan(f,s,(seq,rand.split(k,4)))[1]
    sim=jax.jit(jax.vmap(test,(None,0)))
    for i in range(2):
        t=clock()
        r=np.asarray(sim(st,rand.split(KEY(77),512)))
        print('seconds',clock()-t, 'trace',r[0].tolist(),'success',r[:,-1,2,0].sum(),flush=True)
        assert (r[:,-1,2,0]==2).all()
