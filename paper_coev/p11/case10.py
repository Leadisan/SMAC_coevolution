"""Isolate t=7 from the later decisions of P10 on two original openings. No training."""
import sys,os
sys.path.insert(0,os.environ['F'])
import play
from blind import *
dest=Path(os.environ['U'])/'cases'
d=Z/'held'/'31103'
modes=['off','full','t7','after7','contact7_10','from11','unit3','others']
def init(vec,k):
    for c in vec.parents:c.send(('eval_reset',(panel(k),True)))
    rows=[c.recv()for c in vec.parents]
    for o,_,_,m in rows:
        i=int(o[:,87].argmax());pos=o[:,87:89]*32
        m.update(slot=i,initial_gap=float(np.linalg.norm(pos-pos[i],axis=1)[np.arange(5)!=i].min()))
    return [np.stack(v) for v in list(zip(*rows))[:3]]+[[r[-1]for r in rows]]
orig=play.signals
def toggle(lib,o,av,prev,t,lead,tac):
    b,w,e,g=orig(lib,o,av,prev,t,lead,tac)
    act=np.zeros((8,5),bool)
    tick=t[0]
    act[1]=True;act[2]=tick==7;act[3]=tick>7;act[4]=7<=tick<=10;act[5]=tick>=11
    act[6,3]=True;act[7]=True;act[7,3]=False
    b[..., -5:-1]*=act[:,:,None,None]
    return b,w,e,g
play.signals=toggle;play.reset=init
@torch.no_grad()
def run(vec,j):
    seed=IDFIRST+j
    k,lib,tac=config(31103,'BB')
    assert lib[-1]['name']=='zealot_relief_approach'and len(lib[-1]['features'])==4
    assert sha(path(31103)/'BB.pt')==read(path(31103)/'BB.json')['ck']
    trace=[]
    def rec(o,av,prev,tick,lead,start,live,act,eps):
        assert np.take_along_axis(av[live],act[live,:,None],axis=2).all()
        trace.append([o.copy(),av.copy(),act.copy()])
    eps=evaluate(vec,31103,k,lib,tac,seed,8,observe=rec)
    save(dest/f'{seed}.json',dict(zip(modes,eps)))
    o,av,a=map(np.stack,zip(*trace))
    np.savez_compressed(dest/f'{seed}.npz',o=o,av=av,a=a)
    for idx,v in enumerate(eps):
        print(j,modes[idx],v['win'],len(v['trace']),v['trace'][7][10])
    for idx,label in enumerate(['only_old','BB']):
        ref=read(d/(label+'.json'))['episodes'][j]
        print('exact',j,label,eps[idx]==ref)
        assert all(v['initial_state_hash']==ref['initial_state_hash']for v in eps)
        assert eps[idx]['trace']==ref['trace']and eps[idx]['win']==ref['win']
        with np.load(d/(label+'.npz'))as z:
            n=len(ref['trace'])
            for b,h in [(o,'o'),(av,'av'),(a,'act')]:assert np.array_equal(b[:n,idx],z[h][z['ep']==j])
if __name__=='__main__':
    v=StrictVec(8,base_seed=580200)
    try:
        for j in [11,23]:run(v,j)
    finally:v.close()
    print('complete')
