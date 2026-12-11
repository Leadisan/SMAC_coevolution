"""Shared recurrent actor, centralized critic PPO with sequence BPTT.
Independent minimal R-MAPPO-style implementation, not official benchmark reproduction.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from hierarchical_coevolution.lower_learning.learner import compute_gae


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(v,f,indent=2,allow_nan=False)


class Actor(nn.Module):
    def __init__(self,dim=127,actions=11):
        super().__init__();self.encoder=nn.Linear(dim,64);self.rnn=nn.GRUCell(64,64);self.head=nn.Linear(64,actions)
        nn.init.orthogonal_(self.head.weight,.01);nn.init.zeros_(self.head.bias)
    def forward(self,x,h):
        h=self.rnn(torch.tanh(self.encoder(x)),h);return self.head(h),h

class Critic(nn.Module):
    def __init__(self,dim=154):
        super().__init__();self.encoder=nn.Linear(dim,64);self.head=nn.Linear(64,1)
    def forward(self,x):return self.head(torch.tanh(self.encoder(x))).squeeze(-1)


def save(out,a,c,opt,seed,version,metrics):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.save({'actor':a.state_dict(),'critic':c.state_dict(),'optimizer':opt.state_dict(),'seed':seed,'version':version},out/'checkpoint.pt')
    write(out/'policy.json',{'actor':{k:v.tolist() for k,v in a.state_dict().items()},'critic':{k:v.tolist() for k,v in c.state_dict().items()},'version':version,'checkpoint_sha256':sha(out/'checkpoint.pt')})
    write(out/'update.json',metrics)


def update(initial,rollout,out,seed):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed)
    a,c=Actor(),Critic();opt=torch.optim.Adam(list(a.parameters())+list(c.parameters()),lr=3e-4,eps=1e-5)
    version=0
    if initial:
        ck=torch.load(initial,weights_only=True,map_location='cpu');a.load_state_dict(ck['actor']);c.load_state_dict(ck['critic']);opt.load_state_dict(ck['optimizer']);version=ck['version']
        assert ck['seed']==seed
    if not rollout:
        save(out,a,c,opt,seed,version,{'status':'initialized','seed':seed});return
    b=read(rollout);assert b['checkpoint_sha256']==sha(initial) and b['policy_version']==version
    rows=b['transitions'];assert rows,'No option opportunities: do not claim training'
    t=lambda key:torch.tensor(np.array([r[key] for r in rows]),dtype=torch.float32)
    obs,states,mask,actions,active=t('obs'),t('critic_obs'),t('avail_actions').bool(),t('actions').long(),t('actor_active').bool()
    oldlp,oldv=t('old_log_probs'),t('old_value')
    def distribution(logits,avail):return Categorical(logits=logits.masked_fill(~avail,-1e9))
    with torch.no_grad():
        logits,_=a(obs.reshape(-1,127),t('hidden_before').reshape(-1,64));lp=distribution(logits,mask.reshape(-1,11)).log_prob(actions.reshape(-1)).reshape_as(oldlp)
        lerr=(lp-oldlp)[active].abs().max().item();verr=(c(states)-oldv).abs().max().item()
        assert lerr<1e-4 and verr<1e-4,(lerr,verr)
        nv=c(t('next_critic_obs')).numpy()
    adv,ret=compute_gae(t('reward').numpy(),oldv.numpy(),nv,t('bootstrap_mask').numpy(),t('trace_mask').numpy(),.99,.95)
    expanded=np.repeat(adv[:,None],5,axis=1);aa=expanded[active.numpy()];norm=torch.tensor((expanded-aa.mean())/(aa.std()+1e-8));ret=torch.tensor(ret)
    # Preserve ordered full option segments. A truncated batch uses its recorded initial memory.
    groups=[]
    for i,r in enumerate(rows):
        if i==0 or r['option_id']!=rows[i-1]['option_id'] or r['env_step']!=rows[i-1]['env_step']+1:groups.append([])
        groups[-1].append(i)
    before=torch.cat([p.detach().flatten() for p in a.parameters()]).clone();losses=[]
    for epoch in range(4):
        for g in groups:
            h=torch.tensor(rows[g[0]]['hidden_before'],dtype=torch.float32);logps=[];ents=[]
            for i in g:
                h=h*active[i,:,None];logits,h=a(obs[i],h);d=distribution(logits,mask[i]);logps.append(d.log_prob(actions[i]));ents.append(d.entropy())
            logp=torch.stack(logps);entropy=torch.stack(ents);ratio=(logp-oldlp[g]).exp();valid=active[g]
            if not valid.any():continue
            pg=-torch.minimum(ratio*norm[g],ratio.clamp(.8,1.2)*norm[g])[valid].mean()
            val=c(states[g]);vclip=oldv[g]+(val-oldv[g]).clamp(-.2,.2)
            vl=.5*torch.maximum((val-ret[g]).square(),(vclip-ret[g]).square()).mean()
            loss=pg+.5*vl-.01*entropy[valid].mean();assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(a.parameters())+list(c.parameters()),.5,error_if_nonfinite=True);opt.step();losses.append(loss.item())
    delta=torch.linalg.vector_norm(torch.cat([p.detach().flatten() for p in a.parameters()])-before).item();assert delta>0
    save(out,a,c,opt,seed,version+1,{'status':'updated','env_steps':b['env_steps'],'option_steps':len(rows),'active_actor_samples':int(active.sum()),'optimizer_steps':len(losses),'actor_delta_l2':delta,'old_logprob_error':lerr,'old_value_error':verr,'sequence_count':len(groups),'rollout_sha256':sha(rollout),'input_checkpoint_sha256':sha(initial),'mean_loss':float(np.mean(losses))})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial');p.add_argument('--rollout');p.add_argument('--out',required=True);p.add_argument('--seed',type=int,required=True);args=p.parse_args();update(args.initial,args.rollout,args.out,args.seed)
