"""Behavioral probes using the same pre-adaptation dev states. Not additional training."""
from choices import *
import multiprocessing,csv,sys
from learn4 import *
from train4 import restore
@jax.jit
def auxiliary(w,f,bases,legal,t):
    x=inputs(f,j.full((B,),t))
    full,_=net(w,x,bases,legal)
    base,_=net(w,x,j.zeros_like(bases),legal)
    return full-base
def probes(s,k,states,act):
    d=root(s)
    q=load(d/(k+'.json'))
    assert q['model']==sha(d/(k+'.npz'))
    weights=restore(d,k)[0]
    lib=q['bank']
    start=vars_at(states[0],'i_')
    out=[]
    for t,f in enumerate(states[:-1]):
        m=legal_at(f)
        prev=act[t-1]if t else np.zeros_like(act[0])
        basis0,_=basis(lib,settings(f,t,start,prev),len(f))
        residual=np.asarray(auxiliary(weights,f,basis0,m,j.array(t)))
        action=lambda x:np.asarray(pick(weights,f,m,x,KEY(950000+t),j.array(False),j.array(t)))[active]
        active=m.sum(-1)>1
        center=(residual-(residual*m).sum(-1,keepdims=True)/m.sum(-1,keepdims=True))*m
        out.append((center[active],action(basis0),action(np.zeros_like(basis0)),np.where(active)[1]))
    return [np.concatenate(x)for x in zip(*out)]
def team(s):
    def ref(k):
        with np.load(root(s)/(k+'_dev.npz')) as z:return z['states'],z['actions']
    f,a=ref('base')
    b=probes(s,'base',f,a)
    assert (a[legal_at(f[:-1]).sum(-1)>1]==b[1]).all()
    if 'partial'in sys.argv:return []
    models=dict(own=(s,'f113'),replay=(s,'m113'),pre=(s,'f003'),ppo=(s,'ppo3'),donor=(donor(s),'f113'),
                otherstage=(s,'otherstage3'),foreign=(s,'foreign3'))
    sig={n:probes(*v,f,a)for n,v in models.items()}
    assert load(root(s)/'m113.json')['bank']==load(root(donor(s))/'f113.json')['bank']
    out=[]
    for l,r in [('own','replay'),('own','pre'),('own','ppo'),('replay','ppo'),('replay','donor'),('replay','otherstage'),('own','foreign')]:
        h,y,x,i=sig[l];g,z,w,j=sig[r]
        assert (i==j).all()
        for role in [-1,0,1,2]:
            m=i==role if role>=0 else i>=0
            out.append(dict(team=s,left=l,right=r,role=role,decisions=int(m.sum()),
                same=int((y[m]==z[m]).sum()),same_base=int((x[m]==w[m]).sum()),left_changed=int((x[m]!=y[m]).sum()),
                right_changed=int((w[m]!=z[m]).sum()),same_change=int(((x[m]!=y[m])&(w[m]!=z[m])&(y[m]==z[m])).sum()),
                prod=float((h[m]*g[m]).sum()),left_sq=float((h[m]**2).sum()),right_sq=float((g[m]**2).sum())))
    return out
def run():
    if 'partial'not in sys.argv:assert sha(W/'analysis.sha256')==load(W/'sealed.json')['analysis']
    assert jax.default_backend()=='gpu'
    gpu=int(sys.argv[1])
    rows=sum([team(s) for s in SEEDS[gpu::4]],[])
    if rows:
        with (W/f'replay_probe{gpu}.csv').open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('validated',len(SEEDS[gpu::4]),'base histories',len(rows),'rows')
if __name__=='__main__':run()
