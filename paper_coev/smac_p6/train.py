from play import *
def train(vec,s,a,r):
    k=key(a,r)
    parent=key(a,r-1)
    d=path(s)
    p=d/(k+'.json')
    if p.exists():return
    row=read(d/(parent+'.json'))
    lib=row['bank']
    if a!='ppo':lib=extend(lib,read(d/'plans'/(k+'.json')))
    validate(lib)
    rng=s*100+r
    torch.manual_seed(rng)
    model,w=new(s,parent,lib)
    model.train()
    initial=w.detach().clone()
    actors=model.actor_parameters()
    critics=model.critic_parameters()
    init_p=[x.detach().clone()for x in actors]
    opt=torch.optim.Adam([dict(params=actors,lr=2.0e-5),dict(params=critics,lr=1e-4),dict(params=[w],lr=0.008)],eps=1e-5)
    ids=list(range(N))
    counter=np.zeros(N,int)
    cases=[]
    def restart(ii):
        seeds=[4100000+SEEDS.index(s)*100000+r*20000+int(counter[i])*N+i for i in ii]
        rows=reset(vec,ii,seeds,False)
        counter[ii]+=1
        cases.extend(row[-1]for row in rows)
        return rows
    o,st,av=[np.stack(v) for v in list(zip(*restart(ids)))[:3]]
    t=np.zeros(N,int)
    ha=torch.zeros((1,N*5,model.hidden_dim),device=device)
    hc=ha.clone()
    last=torch.zeros((N*5,11),device=device)
    prev=-np.ones((N,5),'f')
    ident=torch.eye(5,device=device).repeat(N,1)
    mask=torch.zeros((N*5,1),device=device)
    ledger=[]
    usage=np.zeros((len(lib),2),int)
    def cin():
        return model.build_critic_input(tensor(st).repeat_interleave(5,0),tensor(o).flatten(0,1),ident)
    for batchid in range(BATCHES):
        ha0,hc0=ha,hc
        batch=[]; wins=[]; native=[]; extra=[]
        with torch.no_grad():
            for tick in range(H):
                b,bonus,ev=signals(lib,o,av,prev,t)
                if lib:usage+=np.stack(ev).sum((1,2))
                x=model.build_actor_input(tensor(o).flatten(0,1),last,None)
                c=cin()
                u=tensor(b).flatten(0,1)
                av_t=tensor(av).flatten(0,1)
                l,ha=actor(model,w,x[None],u[None],av_t[None],ha,mask[None])
                v,hc=model._encode_critic(c[None],hc,mask[None])
                dist=torch.distributions.Categorical(logits=l[0])
                ac=dist.sample()
                logp=dist.log_prob(ac)
                act=ac.cpu().numpy().reshape(N,5)
                results=take(vec,ids,act)
                done=np.array([row[4] for row in results])
                team=np.array([row[3] for row in results],'f')
                aux=.05*np.take_along_axis(bonus,act[...,None],axis=2)[...,0]
                native.append(float(team.mean()));extra.append(float(np.abs(aux).mean()))
                rew=tensor(team[:,None]+aux).flatten()
                nxt=tensor(~done).repeat_interleave(5)[:,None]
                batch.append((x,c,u,av_t,ac,logp,model.value_norm.denormalize(v[0]),rew,mask,nxt[:,0]))
                mask=nxt
                t+=1
                t[done]=0
                last=F.one_hot(ac,11).float()*mask
                prev=act.astype('f')
                prev[done]=-1
                for i,(oo,ss,aa,_,end,info)in enumerate(results):
                    if not end:o[i],st[i],av[i]=oo,ss,aa
                    else:wins.append(int(info.get('battle_won',False)))
                ii=np.flatnonzero(done).tolist()
                if ii:
                    for i,(oo,ss,aa,_)in zip(ii,restart(ii)):o[i],st[i],av[i]=oo,ss,aa
            xx,cc,uu,avail,actions,lp,values,rewards,masks,post=[torch.stack(v)for v in zip(*batch)]
            vs,_=model._encode_critic(cin()[None],hc,mask[None])
            vn=model.value_norm.denormalize(vs[0])
            gae=0
            ad=torch.zeros_like(values)
            for j in reversed(range(H)):
                gae=rewards[j]+.99*post[j]*vn-values[j]+.99*.95*post[j]*gae
                ad[j]=gae
                vn=values[j]
            alive=avail[:,:,0]<.5
            target=ad+values
            model.value_norm.update(target[alive])
            norm=model.value_norm.normalize(target)
            adv=((ad-ad[alive].mean())/(ad[alive].std()+1e-6))[alive]
        losses=[]
        for epoch in range(4):
            logits,_=actor(model,w,xx,uu,avail,ha0,masks)
            d2=torch.distributions.Categorical(logits=logits)
            dif=(d2.log_prob(actions)-lp)[alive]
            mismatch=dif.abs().max().item()
            if epoch==0:assert mismatch<.002,(s,k,batchid,mismatch)
            ratio=dif.exp()
            policy=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()-.002*d2.entropy()[alive].mean()
            pred,_=model._encode_critic(cc,hc0,masks)
            value=.5*(pred[alive]-norm[alive]).square().mean()
            opt.zero_grad()
            (policy+value).backward()
            for group in (actors,critics,[w]):torch.nn.utils.clip_grad_norm_(group,1.,error_if_nonfinite=True)
            opt.step()
            losses.append([policy.item(),value.item(),mismatch])
        ledger.append(dict(batch=batchid,updates=losses,steps=N*H,games=len(wins),wins=sum(wins),mean_reward=float(np.mean(native)),mean_abs_bonus=float(np.mean(extra))))
        print(s,k,batchid+1,len(wins),sum(wins),time.time(),flush=True)
    f=d/(k+'.pt')
    torch.save(dict(net=model.state_dict(),w=w.detach()),f)
    delta=float(torch.stack([(v.detach()-v0).square().sum()for v,v0 in zip(actors,init_p)]).sum().sqrt().item())
    assert delta>0
    episodes=evaluate(vec,s,k,lib,3710000,DEV)
    save(p,dict(ck=sha(f),parent=parent,parent_model=row['ck'],rng=rng,bank=lib,usage=usage.tolist(),
        actor_change=delta,weights=w.detach().norm(dim=0).cpu().numpy().round(5).tolist(),weight_update=(w.detach()-initial).norm(dim=0).cpu().tolist(),
        ledger=ledger,training_resets=cases,dev=episodes))
def worker(s):
    vec=SubprocSMACVecEnv(N,base_seed=s*100)
    try:
        base_run(vec,s)
        start=time.time()
        todo={}
        for r in (1,2,3):
            for a in ARMS:todo.setdefault(key(a,r),(a,r))
        while todo:
            if time.time()-start>14400:raise TimeoutError(todo)
            for k,(a,r)in list(todo.items()):
                if (path(s)/(k+'.json')).exists():del todo[k];continue
                if not (path(s)/(key(a,r-1)+'.json')).exists():continue
                if a!='ppo' and not (path(s)/'plans'/(k+'.json')).exists():continue
                train(vec,s,a,r)
                del todo[k]
                break
            else:time.sleep(2)
    finally:vec.close()
if __name__=='__main__':worker(SEEDS[int(sys.argv[1])])
