"""Additional training branches, fixed before seeing any GPT-trained outcome."""
from programs import *
from choices import decision
AUX=['features','pay','first']
def ablation(s,arm,r,bank):
    if arm not in AUX:return decision(s,arm,r,bank)
    if arm=='first' and r>1:return empty()
    a=load(root(s)/'plans'/(key('full',r)+'.json'))
    if arm=='features':
        for v in a['invent']+a['revise']:v['reward']='0'
    if arm=='pay':
        for v in a['invent']:v['features']=['0*a']*len(v['features'])
    return a
if __name__=='__main__':
    import train3 as train
    import sys
    assert train.jax.default_backend()=='gpu'
    train.decision=ablation
    st=train.template()
    dev=np.load(W/'dev.npy')
    for item in sys.argv[2:]:
        for s in SEEDS[int(sys.argv[1])::4]:
            train.train(st,s,item[:-1],int(item[-1]),dev)
    print('complete',train.time.time(),flush=True)
