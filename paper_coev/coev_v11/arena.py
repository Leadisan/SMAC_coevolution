"""Identical deterministic background and option semantics in MAPPO and evaluation."""
from collections import Counter
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from paper_coev.coev_v9.primitives_v9 import ROLE_TO_ID_V9,extract_live_team_state_v9
from paper_coev.coev_v9.scheduler_v9 import TeamSkillSchedulerV9
from paper_coev.coev_v9.policy_v9 import load_v9_policy
from .common import BASE,SLOTS,sha,require,digest
from .contracts import Route,features
from paper_coev.coev_v10.contracts import augment
from .policy import Option,frozen_logits,prior,DIM

def load_actors(model,library,device):
    require(sha(model['ckpt'])==model['sha'],'base hash')
    base=load_v9_policy(model['ckpt'],device)[0].eval().requires_grad_(False)
    actors={}
    for k,item in library.items():
        if 'ckpt' in item:
            require(sha(item['ckpt'])==item['sha'],'option hash')
            actors[k]=Option().to(device)
            actors[k].load_state_dict(torch.load(item['ckpt'],map_location=device,weights_only=True))
            actors[k].eval().requires_grad_(False)
    return base,actors

class Engine:
    def __init__(self,plan,lib,base,actors,workers,device,n=5,training=None):
        self.plan,self.lib,self.base,self.actors=plan,lib,base,actors
        self.sched=TeamSkillSchedulerV9(BASE,SLOTS,None,workers,device)
        self.device=device
        self.n=n
        self.la=torch.zeros(workers,n,n+6,device=device)
        self.h=torch.zeros(workers,n,base.hidden_dim,device=device)
        self.train=training
        self.route={}
        self.previous={}
        self.info={}
        self.batch=None
    def reset_env(self,w,obs,avail):
        self.la[w].zero_()
        self.h[w].zero_()
        self.sched.reset_env(w,obs,avail)
        self.previous[w]=None
        self.info[w]=dict(steps=Counter(),guides=Counter(),attack=Counter(),edge=Counter(),entries={},
             contact=None,first_loss=None,total=0,trace=[],actions=hashlib.sha256(),parallel=0,
             early={},final={})
    def reset_envs(self,env_indices,obs_batch,avail_batch):
        for w,o,a in zip(env_indices,obs_batch,avail_batch,strict=True):self.reset_env(w,o,a)
    def observe(self,w,s,end=False):
        rec=self.info[w]
        t=s['step_idx']
        live=s['alive']
        if rec['first_loss'] is None and live.sum()<5:
            rec['first_loss']=t
        if s['enemy_visible'] and rec['contact'] is None:rec['contact']=t
        if t in (8,16,24) or end:
            snapshot=dict(step=t,alive=int(live.sum()),hp=round(float(s['vit'][live].sum()),3),
                radius=round(float(s['live_spread']),3),ready=int(s['can_attack'].sum()),
                exposed=int((live & (s['utypes']!=1) & (s['nearest_en_dist']<.5)).sum()))
            for a in (8,16,24):
                if a==t or end and t<a:rec['early'][str(a)]=snapshot
            if end:rec['final']=snapshot
    def on_terminal(self,w,obs,avail):
        s=extract_live_team_state_v9(obs,avail,step_idx=self.sched.step_idx[w],
                  first_contact_step=self.sched.first_contact_step[w],opening_cell=self.sched.opening_cell[w])
        self.observe(w,s,True)
    def get_env_telemetry(self,w):
        rec=self.info[w]
        route=self.route[w]
        return dict(opening_cell=route.cell,roster=route.roster,contact=rec['contact'],release=route.release,
            skill_step_counts=dict(rec['steps']),guide_counts=dict(rec['guides']),attacks=dict(rec['attack']),
            edge_stops=dict(rec['edge']),entries=rec['entries'],first_loss=rec['first_loss'],
            snapshots=rec['early'],final=rec['final'],trace=rec['trace'],total_alive_agent_steps=rec['total'],
            total_episode_steps=self.sched.step_idx[w],parallel_steps=rec['parallel'],actions_sha256=rec['actions'].hexdigest())
    @torch.no_grad()
    def act(self,obs_batch,avail_batch,env_indices,deterministic=True):
        ids=list(env_indices)
        n=self.n
        b=len(ids)
        zi=np.zeros((b,n),np.int64)
        ri=np.zeros_like(zi)
        g=np.zeros((b,n,12),np.float32)
        x=np.zeros((b,n,n+6,DIM),np.float32)
        masks={k:np.zeros((b,n),bool) for k in self.actors}
        meta=[]
        for j,w in enumerate(ids):
            o,av=obs_batch[j],avail_batch[j]
            orig=self.sched.plan_step_assignments(w,o,av)
            s=augment(orig[0],av)
            if not s['step_idx']:self.route[w]=Route(self.plan,self.lib,s)
            rt=self.route[w]
            groups=rt.assign(s)
            z,r,_,g[j]=orig[1:5]
            zi[j]=[SLOTS[k] for k in z]
            ri[j]=[ROLE_TO_ID_V9[k] for k in r]
            for k,mask in groups.items():masks[k][j]=mask
            if groups:x[j]=features(s,groups,rt.tasks)
            meta.append((s,groups,z))
            if not self.train:self.observe(w,s)
        def tensor(x):return torch.as_tensor(x,device=self.device)
        o=tensor(obs_batch).float()
        av=tensor(avail_batch).float()
        idx=tensor(ids)
        la=self.la.index_select(0,idx)
        h=self.h.index_select(0,idx)
        logits,hn=frozen_logits(self.base,o.flatten(0,1),la.flatten(0,1),tensor(zi).flatten(),
                tensor(ri).flatten(),tensor(g).flatten(0,1),h.reshape(1,b*n,-1))
        self.h.index_copy_(0,idx,hn.reshape(b,n,-1))
        logits=logits.view(b,n,-1)
        act=logits.masked_fill(av<.5,-1e9).argmax(-1)
        if self.train or any(m.any() for m in masks.values()):
            x=tensor(x)
            p=prior(logits,av)
            if self.train:
                require(not deterministic,'training action mode')
                mask=tensor(masks[self.train])
                d=torch.distributions.Categorical(logits=self.actors[self.train](x,p))
                sample=d.sample()
                act=torch.where(mask,sample,act)
                self.batch=(x,p,mask,sample,d.log_prob(sample))
            for k,m in masks.items():
                if k!=self.train and m.any():act=torch.where(tensor(m),self.actors[k](x,p).argmax(-1),act)
        self.la.index_copy_(0,idx,F.one_hot(act,num_classes=n+6).float())
        a=act.cpu().numpy()
        for w,(s,groups,z),arr in zip(ids,meta,a):
            self.sched.step_idx[w]+=1
            self.route[w].last=arr.copy()
            self.previous[w]=(s,groups,arr)
            if self.train:continue
            rec=self.info[w]
            rec['actions'].update(arr.astype(np.int64).tobytes())
            rec['total']+=s['alive_count']
            names=['base']*n
            first=False
            for k,mask in groups.items():
                if k not in rec['entries']:
                    rec['entries'][k]=s['step_idx']
                    first=True
                for i in np.flatnonzero(mask):
                    require(names[i]=='base' and s['alive'][i],'role collision')
                    names[i]=k
            rec['parallel']+=int('F' in groups and 'R' in groups)
            for i in np.flatnonzero(s['alive']):
                rec['steps'][names[i]]+=1
                rec['guides'][z[i]]+=1
                rec['attack'][names[i]]+=int(arr[i]>=6)
                rec['edge'][names[i]]+=int(s['edge'][i] and arr[i]==1)
            if first or s['step_idx'] in (0,8,16,24) or self.route[w].release==s['step_idx']:
                rec['trace'].append(dict(step=s['step_idx'],roles=names,commands=arr.tolist(),
                    hp=s['vit'].round(2).tolist(),radius=round(s['live_spread'],2),ready=int(s['can_attack'].sum())))
        return a
