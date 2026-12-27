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
from .contracts import Route,augment,events,transition,WEIGHTS
from .policy import Option,frozen_logits,inputs,prior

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

def summary(s):
    return dict(t=s['step_idx'],phase=s['phase'],alive=int(s['alive_count']),
        vitality=np.round(s['vit'],2).tolist(),types=s['utypes'].tolist(),
        radius=round(s['live_spread'],2),can_attack=s['can_attack'].astype(int).tolist(),
        visible=int(s['n_enemies_visible']))

class Trial:
    def __init__(self,c,s,task):
        self.start=c['start']
        self.lead=c['lead']
        self.members=[self.lead]+c['helpers']
        self.health=s['vit'].copy()
        self.task=task
        self.entry=digest([self.start,self.members,s['xy'].tolist(),s['vit'].tolist(),c['target']])
        self.score=0.
        self.components=np.zeros(len(WEIGHTS))
        self.actions=hashlib.sha256()
        self.frames=0
        self.end=None
        self.after=None
        self.stop=0
        self.shots=0
        self.lead_actions=[]
        self.episode_hps=None
    def record(self,s,c,a):
        self.actions.update(a[self.members].astype('int16').tobytes())
        self.frames+=1
        self.shots+=int(np.sum(a[self.members]>=6))
        self.stop+=int(np.sum(a[self.members]==1))
        self.lead_actions.append(int(a[self.lead]))
    def follow(self,s,n,c,a):
        q,v=transition(s,n,c,a,self.task)
        self.score+=q
        self.components+=v
    def observe(self,s,terminal=False):
        if self.after is not None:return
        age=s['step_idx']-self.start
        if self.end is None and (age>=self.task['duration'] or not s['alive'][self.lead]
                or not s['alive'][self.members[1:]].any() or terminal):
            self.end=age
        if self.end is not None and (terminal or age>=self.end+4):
            live=s['alive']
            hp=np.where(live,s['vit'],0.)
            self.after=dict(lead_alive=int(live[self.lead]),team_hp_delta=float((hp-self.health).sum()),
              partner_deaths=int((~live[self.members[1:]]).sum()),group_loss=float((self.health-hp)[self.members].sum()),
              post_steps=int(age-self.end))
    def result(self):
        require(self.after is not None and self.frames>0,'incomplete window')
        return dict(entry=self.entry,t=self.start,lead=self.lead,roles=self.members,frames=self.frames,
            actions=self.actions.hexdigest()[:16],lead_commands=self.lead_actions,attack_commands=self.shots,
            stop_commands=self.stop,score=round(self.score,6),
            raw=dict(zip(WEIGHTS,self.components.round(6).tolist())),**self.after)

class Engine:
    def __init__(self,plan,lib,base,actors,workers,device,n=5,training=None):
        self.plan=plan
        self.lib=lib
        self.base=base
        self.actors=actors
        self.sched=TeamSkillSchedulerV9(BASE,SLOTS,None,workers,device)
        self.device=device
        self.n=n
        self.la=torch.zeros(workers,n,n+6,device=device)
        self.h=torch.zeros(workers,n,base.hidden_dim,device=device)
        self.train=training
        self.roster={}
        self.route={}
        self.previous={}
        self.info={}
        self.windows={}
        self.batch=None
        self.last_shaping={}
        self.wide={}
        self.giant={}
    def reset_env(self,w,obs,avail):
        self.la[w].zero_()
        self.h[w].zero_()
        self.sched.reset_env(w,obs,avail)
        self.route[w]=Route(self.plan,self.lib)
        self.previous[w]=None
        self.windows[w]={}
        self.last_shaping[w]=0.
        self.info[w]=dict(steps=Counter(),guides=Counter(),fires=Counter(),entries=Counter(),
                 opportunity={},first_loss=None,total=0,trace=[],actions=hashlib.sha256(),parallel=0)
    def reset_envs(self,env_indices,obs_batch,avail_batch):
        for w,o,a in zip(env_indices,obs_batch,avail_batch,strict=True):
            self.reset_env(w,o,a)

    def _observe(self,w,s,terminal=False):
        self.last_shaping[w]=0.
        if self.previous[w] is None:return
        st,c,a=self.previous[w]
        if self.train:return
        rec=self.info[w]
        if rec['first_loss'] is None and s['alive_count']<self.n:
            rec['first_loss']=summary(s)
        if c:
            win=self.windows[w][c['skill']]
            if win.start==c['start']:
                win.follow(st,s,c,a)
        for win in self.windows[w].values():win.observe(s,terminal)

    def on_terminal(self,w,obs,avail):
        s=extract_live_team_state_v9(obs,avail,step_idx=self.sched.step_idx[w],
                  first_contact_step=self.sched.first_contact_step[w],opening_cell=self.sched.opening_cell[w])
        self._observe(w,augment(s,avail),True)

    def get_env_telemetry(self,w):
        rec=self.info[w]
        return dict(opening_cell=self.sched.opening_cell[w],wide=self.wide[w],giant=self.giant[w],
            skill_step_counts=dict(rec['steps']),guide_counts=dict(rec['guides']),executed_commands=dict(rec['fires']),
            activations=dict(rec['entries']),opportunities=rec['opportunity'],first_loss=rec['first_loss'],
            windows={k:x.result() for k,x in self.windows[w].items()},trace=rec['trace'],
            total_alive_agent_steps=rec['total'],total_episode_steps=self.sched.step_idx[w],
            parallel_steps=rec['parallel'],actions_sha256=rec['actions'].hexdigest())

    @torch.no_grad()
    def act(self,obs_batch,avail_batch,env_indices,deterministic=True):
        ids=list(env_indices)
        n=self.n
        b=len(ids)
        zi=np.zeros((b,n),np.int64)
        ri=np.zeros_like(zi)
        g=np.zeros((b,n,12),np.float32)
        extra=np.zeros((b,n,15),np.float32)
        enemy=np.zeros((b,n,n,5),np.float32)
        edge=np.zeros((b,n),bool)
        masks={k:np.zeros((b,n),bool) for k in self.actors}
        meta=[]
        for j,w in enumerate(ids):
            o,av=obs_batch[j],avail_batch[j]
            orig=self.sched.plan_step_assignments(w,o,av)
            s=augment(orig[0],av)
            if not self.sched.step_idx[w]:
                p=s['xy']
                self.wide[w]=bool(np.square(p[:,None]-p[None,:]).sum(-1).max()>36.)
                self.giant[w]=bool((s['utypes']==2).any())
            s['wide']=self.wide[w]
            self._observe(w,s)
            ev=events(s)
            c=self.route[w].resolve(s,ev)
            z,r,g[j]=self.route[w].assign(orig,c,o,av,self.sched.last_enemy_dir[w])
            zi[j]=[SLOTS[k] for k in z]
            ri[j]=[ROLE_TO_ID_V9[k] for k in r]
            meta.append((s,c,z))
            if not self.train:
                rec=self.info[w]
                # Tasks may start on an available step. A higher-priority candidate may take this step.
                if not c or not c['age']:
                    for name,i in ev.items():
                        rec['opportunity'].setdefault(name,s['step_idx'])
                rec['total']+=s['alive_count']
                rec['guides'].update(z[i] for i in range(n) if s['alive'][i])
                if c and c['age']==0:
                    rec['entries'][c['skill']]+=1
                    if c['skill'] not in self.windows[w]:
                        self.windows[w][c['skill']]=Trial(c,s,self.lib[c['skill']]['task'])
                chosen=set(c['agents']) if c and c['use']=='learned' else set()
                live=[c['skill'] if i in chosen else z[i] for i in range(n) if s['alive'][i]]
                rec['steps'].update(live)
                rec['parallel']+=int(len(set(live))>1)
            if c and c['use']=='learned':
                k=c['skill']
                masks[k][j,c['agents']]=True
                lead=c['lead']
                victim=c['target']
                edge[j]=s['edge']
                f=extra[j]
                f[lead,0]=1.
                f[c['helpers'],1]=1.
                f[:,2]=float(c['second'])
                f[:,3]=c['age']/self.lib[k]['task']['duration']
                f[:,4]=s['vit'][lead]
                f[:,5:7]=(s['xy'][lead]-s['xy'])/10.
                f[:,7:9]=(s['centroid']-s['xy'])/10.
                f[:,9]=s['live_spread']/10.
                f[:,10]=s['alive_count']/n
                f[:,11]=s['edge']
                f[:,12]=s['wide']
                f[:,13]=s['nearest_en_dist']
                f[:,14]=s['can_attack'].mean()
                if victim>=0:
                    enemy[j,:,victim,0]=1.
                enemy[j,:,:,1]=s['shoot'].sum(axis=0)/n
                enemy[j,:,:,2]=s['dist'][lead]
                enemy[j,:,:,3]=s['enemy_hp']
                enemy[j,:,:,4]=s['visible']
        def tensor(x):return torch.as_tensor(x,device=self.device)
        o=tensor(obs_batch).float()
        av=tensor(avail_batch).float()
        gt=tensor(g)
        idx=tensor(ids)
        la=self.la.index_select(0,idx)
        h=self.h.index_select(0,idx)
        logits,hn=frozen_logits(self.base,o.flatten(0,1),la.flatten(0,1),tensor(zi).flatten(),
                tensor(ri).flatten(),gt.flatten(0,1),h.reshape(1,b*n,-1))
        self.h.index_copy_(0,idx,hn.reshape(b,n,-1))
        logits=logits.view(b,n,-1)
        act=logits.masked_fill(av<.5,-1e9).argmax(-1)
        if self.train or any(m.any() for m in masks.values()):
            x,y=inputs(self.base,o,la,gt,tensor(extra),tensor(enemy))
            p=prior(logits,av,tensor(edge))
            if self.train:
                require(not deterministic,'training action mode')
                mask=tensor(masks[self.train])
                d=torch.distributions.Categorical(logits=self.actors[self.train](x,y,p))
                sample=d.sample()
                act=torch.where(mask,sample,act)
                self.batch=(x,y,p,mask,sample,d.log_prob(sample))
            for k,m in masks.items():
                if k!=self.train and m.any():
                    act=torch.where(tensor(m),self.actors[k](x,y,p).argmax(-1),act)
        self.la.index_copy_(0,idx,F.one_hot(act,num_classes=n+6).float())
        a=act.cpu().numpy()
        for w,(s,c,z),arr in zip(ids,meta,a):
            self.sched.step_idx[w]+=1
            self.previous[w]=(s,c,arr)
            if self.train:continue
            rec=self.info[w]
            rec['actions'].update(arr.astype(np.int64).tobytes())
            if c:
                win=self.windows[w][c['skill']]
                if c['start']==win.start:
                    win.record(s,c,arr)
            if len(rec['trace'])<7 and (s['step_idx']==0 or (c and not c['age']) or s['step_idx'] in (8,16,24,32)):
                rec['trace'].append(dict(summary(s),option=c,base_roles=z,commands=arr.tolist()))
            rec['fires']['attack']+=int(np.sum(arr>=6))
            rec['fires']['edge_stop']+=int(((arr==1)&s['edge']).sum())
            rec['fires']['edge_opportunities']+=int(s['edge'].sum())
        return a
