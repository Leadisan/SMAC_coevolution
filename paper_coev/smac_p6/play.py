from features import *
from paper_coev.vec_env import SubprocSMACVecEnv
from paper_coev.coev_v41.networks_v41 import load_v41_model
import torch, torch.nn.functional as F
torch.set_num_threads(1)
device=torch.device('cuda')
def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
def new(s,k,lib):
    net,_=load_v41_model(ck(s),device)
    w=torch.zeros(8,dim(lib),device=device)
    if k!='base':
        data=torch.load(path(s)/(k+'.pt'),map_location=device,weights_only=False)
        net.load_state_dict(data['net'])
        w[:,:data['w'].shape[1]]=data['w']
    return net,torch.nn.Parameter(w)
def actor(net,w,x,u,av,h,mask=None):
    l,h=net._encode_actor(x,h,mask)
    if w.shape[1]:
        obs=x[...,85:92]
        ctx=torch.cat([torch.ones_like(x[...,:1]),obs],-1)
        l=l+torch.einsum('tbn,tban->tba',torch.tanh(ctx@w),u)
    return l.masked_fill(av<.5,-1e9),h
def take(vec,ids,a):
    for i in ids:vec.parents[i].send(('step',a[i].tolist()))
    return [vec.parents[i].recv() for i in ids]
def metrics(o,av,acts):
    E=o[:,4:49].reshape(5,5,9)
    attack=acts[acts>=6]
    return [int(v) for v in [(av[:,0]==0).sum(),(E[:,:,4].max(1)>0).sum(),(av[:,6:].sum(1)>0).sum(),
        len(attack),np.bincount(attack,minlength=11).max(),np.rint(10*o[:,85:87].sum()),
        np.rint(100*o[av[:,0]==0,87:89].std(0).sum()) if np.any(av[:,0]==0) else 0]]+acts.tolist()
@torch.no_grad()
def evaluate(vec,s,k,lib,base,count):
    net,w=new(s,k,lib)
    out=[]
    for j in range(0,count,N):
        live=list(range(N))
        rows=reset(vec,live,list(range(base+j,base+j+N)),True)
        o,st,av=[np.stack(v) for v in list(zip(*rows))[:3]]
        eps=[dict(**row[-1],trace=[])for row in rows]
        hist=torch.zeros((1,N*5,net.hidden_dim),device=device)
        last=torch.zeros((N*5,11),device=device)
        prev=-np.ones((N,5),'f')
        for tick in range(vec.episode_limit):
            b,_,_=signals(lib,o,av,prev,np.full(N,tick))
            x=net.build_actor_input(tensor(o).reshape(-1,92),last,None)
            l,hist=actor(net,w,x[None],tensor(b).flatten(0,1)[None],tensor(av).flatten(0,1)[None],hist)
            act=l[0].argmax(-1)
            last=F.one_hot(act,11).float()
            prev=act.cpu().numpy().reshape(N,5)
            results=take(vec,live,prev)
            for i,(oo,_,aa,rew,done,info)in zip(live.copy(),results):
                eps[i]['trace'].append(metrics(o[i],av[i],prev[i]))
                if done:
                    eps[i]['win']=int(info.get('battle_won',False))
                    live.remove(i)
                else:o[i],av[i]=oo,aa
            if not live:break
        assert not live
        out+=eps
        print(s,k,'evaluated',len(out),time.time(),flush=True)
    return out
def base_run(vec,s):
    p=path(s)/'base.json'
    if not p.exists():
        eps=evaluate(vec,s,'base',[],3710000,DEV)
        save(p,dict(ck=sha(ck(s)),bank=[],dev=eps))
if __name__=='__main__':
    s=SEEDS[int(sys.argv[1])]
    vec=SubprocSMACVecEnv(N,base_seed=s*100)
    try:base_run(vec,s)
    finally:vec.close()
