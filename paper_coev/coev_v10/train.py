"""Role-masked PPO with an immutable repertoire and delayed team returns."""
import time
import hashlib
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from paper_coev.coev_v9.worker import CommonStart
from paper_coev.coev_v9.trainer_v9 import _spec_matches_cells
from paper_coev.coev_v9.stage1 import DisjointPortLedgerEnv,_next_ledger_dir
from paper_coev.vec_env import SMACv2EpisodeFactory
from paper_coev.coev_options.options import extract_ally_xy_vit
from .common import require,sha,digest
from .policy import Option
from .contracts import transition
from .arena import Engine,load_actors

STEPS=(183336,183336,183328)

def initialize(seed,device):
    # Loading a different number of frozen modules advances the CPU generator.
    # Re-seed after all loads, before creating the new actor, critic and samples.
    torch.manual_seed(seed)
    actor=Option().to(device)
    signature=hashlib.sha256()
    for tensor in actor.state_dict().values():
        signature.update(tensor.detach().cpu().numpy().tobytes())
    return actor,signature.hexdigest()

def successor(o):
    # Only the fields used in the objective. Enemy slots are zero outside current visibility.
    xy,vit,alive=extract_ally_xy_vit(o,'protoss')
    block=o[:,4:4+9*len(o)].reshape(len(o),len(o),9)
    vis=(block[:,:,0]>0)|(block[:,:,1]>0)|(block[:,:,4]>0)
    hp=.5*(block[:,:,4]+block[:,:,5])
    return dict(xy=xy,vit=vit,alive=alive,visible=vis.any(0),enemy_hp=np.where(vis,hp,0.).max(0))

def gae(val,rew,stop):
    adv=torch.zeros_like(rew)
    tail=0.
    for t in reversed(range(len(rew))):
        cont=.995*(1.-stop[t])
        tail=rew[t]-val[t]+cont*(val[t+1]+.975*tail)
        adv[t]=tail
    return adv

def update(actor,value,opts,frames,states,rewards,done,progress,device):
    aopt,vopt=opts
    aopt.param_groups[0]['lr']=.00012+.00058*(1-progress)
    vopt.param_groups[0]['lr']=.00020+.00055*(1-progress)
    states=torch.as_tensor(np.stack(states),device=device,dtype=torch.float32)
    rew=torch.as_tensor(rewards,dtype=torch.float32)
    with torch.no_grad():
        val=value(states).squeeze(-1).cpu()
        adv=gae(val,rew,torch.as_tensor(done,dtype=torch.float32))
        target=(val[:-1]+adv).to(device).flatten()
    states=states[:-1].flatten(0,1)
    for _ in range(4):
        for idx in torch.randperm(len(target),device=device).chunk(2):
            vloss=F.smooth_l1_loss(value(states[idx]).squeeze(-1),target[idx])
            vopt.zero_grad(set_to_none=True)
            vloss.backward()
            nn.utils.clip_grad_norm_(value.parameters(),5.)
            vopt.step()
    x,e,p,mask,action,old=[torch.stack(buf) for buf in zip(*frames)]
    active=int(mask.sum().item())
    if active<4:return dict(active=active,updates=0)
    delta=adv.to(device).unsqueeze(-1).expand_as(mask)[mask]
    delta=(delta-delta.mean())/delta.std(unbiased=False).clamp_min(.025)
    x,e,p,action,old=[v[mask] for v in (x,e,p,action,old)]
    lp0=p.log_softmax(-1)
    updates=0
    approx=[]
    for epoch in range(5):
        perm=torch.randperm(active,device=device)
        for idx in perm.split(min(1024,max(96,(active+1)//2))):
            dist=torch.distributions.Categorical(logits=actor(x[idx],e[idx],p[idx]))
            lp=dist.log_prob(action[idx])
            drift=lp-old[idx]
            ratio=drift.clamp(-9,9).exp()
            pg=-torch.minimum(ratio*delta[idx],ratio.clamp(.83,1.17)*delta[idx]).mean()
            kl=(dist.probs*(dist.logits-lp0[idx])).sum(-1).mean()
            loss=pg-(.006+.018*(1-progress))*dist.entropy().mean()+.012*kl
            aopt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            aopt.step()
            updates+=1
            approx.append(float(.5*drift.square().mean().detach()))
        if approx[-1]>.035:break
    return dict(active=active,updates=updates,kl=float(np.mean(approx)),critic=float(vloss.detach()))

def train(root,job,port,device,preflight_steps=None):
    started=time.monotonic()
    rid=job['round']
    key=f'r{rid}'
    native=job['seed']*10000+100000+80000*rid
    steps=preflight_steps or STEPS[rid-1]
    count=8
    require(steps%count==0 and job['plan']['layers'][0]['skill']==key and
            job['plan']['layers'][0]['use']=='learned','budget or training plan')
    torch.manual_seed(native+31)
    np.random.seed(native+31)
    base,others=load_actors(job['base'],job['lib'],device)
    require(key not in others,'already trained slot')
    actor,init_sha=initialize(native+31,device)
    engine=Engine(job['plan'],job['lib'],base,{**others,key:actor},count,device,training=key)
    task=job['lib'][key]['task']
    journal=_next_ledger_dir(root,'train')
    v=DisjointPortLedgerEnv(count,journal,native,port_slot_offset=port)
    log=[]
    try:
        v.parents=[CommonStart(p,native+20000+i) for i,p in enumerate(v.parents)]
        value=nn.Sequential(nn.LayerNorm(v.state_shape),nn.Linear(v.state_shape,256),nn.SiLU(),
                     nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1)).to(device)
        opts=(torch.optim.Adam(actor.parameters(),eps=1e-5),torch.optim.Adam(value.parameters(),eps=1e-5))
        require({id(a) for a in actor.parameters()}.isdisjoint(id(a) for mdl in [base,*others.values()] for a in mdl.parameters())
                and not any(p.requires_grad for m in [base,*others.values()] for p in m.parameters()),'old policies trainable')
        frozen=[(p,p.detach().clone()) for m in [base,*others.values()] for p in m.parameters()]
        factories=[SMACv2EpisodeFactory('protoss','in_dist',5,native+31+1307*(i+1)) for i in range(count)]
        obs=np.zeros((count,5,v.obs_shape),np.float32)
        state=np.zeros((count,v.state_shape),np.float32)
        av=np.zeros((count,5,11),np.float32)
        def reset(which):
            for i in which:
                for _ in range(128):
                    spec=factories[i].next_spec()
                    if i>=5 or _spec_matches_cells(spec,task['cells']):break
                v.parents[i].send(('reset',spec))
            for i in which:
                obs[i],state[i],av[i],_=v.parents[i].recv()
                engine.reset_env(i,obs[i],av[i])
        reset(range(count))
        stats=Counter()
        snapshots={}
        native_sum=dense_sum=abs_dense=0.
        def snapshot(label):
            require(all(torch.isfinite(p).all() for p in actor.parameters()),'nonfinite option')
            file=root/(label+'.pt')
            torch.save(actor.state_dict(),file)
            snapshots[label]=dict(ckpt=str(file),sha=sha(file),steps=stats['steps'])
        while stats['steps']<steps:
            tmax=min(128,(steps-stats['steps'])//count)
            progress=stats['steps']/steps
            frames=[]
            states=[state.copy()]
            rewards,done=np.zeros((2,tmax,count),np.float32)
            for t in range(tmax):
                acts=engine.act(obs,av,range(count),False)
                require((np.take_along_axis(av,acts[...,None],-1)>.5).all(),'illegal action')
                frames.append(engine.batch)
                with v.column('skill_train'):
                    for p,a in zip(v.parents,acts):
                        p.send(('step',a.tolist()))
                    records=[p.recv() for p in v.parents]
                reset_ids=[]
                for w,(o,st,avail,r,term,info) in enumerate(records):
                    s,c,a=engine.previous[w]
                    bonus=0.
                    if c and c['skill']!=key and c['use']=='learned':
                        stats['retained_'+c['skill']]+=len(c['agents'])
                    if c and c['skill']==key:
                        require(all(s['alive'][i] for i in c['agents']),'dead unit credited')
                        bonus,raw=transition(s,successor(o),c,a,task)
                        stats['frames']+=1
                        stats['lead']+=1
                        stats['support']+=len(c['agents'])-1
                        stats['entries']+=int(c['age']==0)
                        stats['edge']+=int(s['edge'][c['agents']].sum())
                        stats['stop_edge']+=int(((a[c['agents']]==1)&s['edge'][c['agents']]).sum())
                    win=bool(info.get('battle_won',False))
                    # Dense local learning first, then emphasize native returns through handover.
                    shaped=(2.4 if progress<.5 else .75)*np.clip(bonus,-.6,.6)
                    team=.3*float(r)-float(term and not win)
                    rewards[t,w]=team+shaped
                    native_sum+=team
                    dense_sum+=shaped
                    abs_dense+=abs(shaped)
                    done[t,w]=float(term)
                    if term:
                        stats['episodes']+=1
                        stats['wins']+=int(win)
                        reset_ids.append(w)
                    else:
                        obs[w],state[w],av[w]=o,st,avail
                if reset_ids:reset(reset_ids)
                states.append(state.copy())
                stats['steps']+=count
            up=update(actor,value,opts,frames,states,rewards,done,progress,device)
            stats['active']+=up['active']
            stats['updates']+=up['updates']
            if 'early' not in snapshots and stats['steps']>=steps//2:snapshot('early')
            if stats['steps']%16384==0 or stats['steps']==steps:
                log.append(dict(steps=stats['steps'],active=stats['active'],fps=round(stats['steps']/(time.monotonic()-started),1),last=up))
                print(job['tag'],log[-1],flush=True)
        require(stats['updates']>0 and stats['active']==stats['lead']+stats['support'] and stats['support']>0,'inactive role training')
        require(all(torch.equal(p,x) for p,x in frozen),'old actor drift')
        require(actor.attack[-1].weight.abs().max().item()+actor.move.weight.abs().max().item()>0,'zero delta')
        snapshot('late')
        rec=dict(job_sha=digest(job),stats=dict(stats),journal=str(journal),steps=v.counts(),history=log,snapshots=snapshots,
            resets=[c.identities for c in v.parents],first=[c.first_state for c in v.parents],initial_net=init_sha,old_unchanged=True,
            native_scaled=native_sum,shaping=dense_sum,abs_shaping=abs_dense,
            move_norm=actor.move.weight.norm().item(),attack_norm=actor.attack[-1].weight.norm().item(),
            seconds=round(time.monotonic()-started,1))
        require(stats['steps']==steps==rec['steps']['skill_train']==sum(rec['steps'].values()),'steps')
        return rec
    finally:
        v.close()
