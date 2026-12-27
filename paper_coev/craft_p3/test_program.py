"""Isolated interface test using the non-evaluation pilot panel and two artificial programs."""
from learn3 import *
def run(g):
    assert jax.default_backend()=='gpu'
    sample_board=np.load(W/'pilot.npy')
    env=template()
    pair=init(7340+g)
    # No upper decisions, formal examples, or old policy data used here
    lib=[dict(name='turn',gate='role==1 or role==2',features=['a==left','a==right','a==up','a==down','a==do'],
        reward='(n_fw-fw)+(n_ms-ms)',success='n_fw!=fw or n_ms!=ms'),
        dict(name='signal',gate='role==0',features=['a==askW','a==askS']+['(prev==wait and a==down)']*10,
             success='n_wood or n_stone',reward='0')]
    validate(lib)
    pair,base,_=batch(env,pair,sample_board,[],50000,False)
    enlarged=resize(pair,lib)
    enlarged,before,_=batch(env,enlarged,sample_board,lib,50000,False)
    assert np.array_equal(base['actions'],before['actions'])
    for n in range(2):
        enlarged,tr,stats=batch(env,enlarged,array(7340+g,n),lib,50000+40*n,True)
    assert np.linalg.norm(np.asarray(enlarged[0][-1]))>0
    assert not np.asarray(enlarged[0][-1])[:,:,17:].any()
    print('complete',g,stats['exposure'],stats['usage'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
