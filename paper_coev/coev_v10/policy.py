"""Independent option actor. Shared frozen controller supplies the action prior."""
import torch
from torch import nn
import torch.nn.functional as F

SELF=12+7+7+15
ENEMY=9+5

def prior(logits,avail,edge):
    # Broaden exploration of STOP near the range boundary and of legal alternative targets.
    # This transformation preserves every greedy action, even in an exact tie.
    raw=logits.masked_fill(avail<.5,-1e9)
    d=((raw-raw.amax(-1,keepdim=True))*.65).clamp(min=-5.)
    d[...,1]=torch.where(edge,d[...,1].clamp_min(-.85),d[...,1])
    d[...,6:]=d[...,6:].clamp_min(-3.0)
    return d.masked_fill(avail<.5,-1e9)

class Option(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_net=nn.Sequential(nn.Linear(SELF,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.targets=nn.Sequential(nn.Linear(ENEMY,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.merge=nn.Sequential(nn.Linear(96,80),nn.LayerNorm(80),nn.SiLU())
        self.move=nn.Linear(80,6)
        self.attack=nn.Sequential(nn.Linear(112,48),nn.SiLU(),nn.Linear(48,1))
        for l in [self.move,self.attack[-1]]:
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(self,x,e,p):
        h=self.self_net(x)
        z=self.targets(e)
        h=self.merge(torch.cat([h,z.amax(-2)],-1))
        a=self.attack(torch.cat([h.unsqueeze(-2).expand(*z.shape[:-1],80),z],-1))
        delta=torch.cat([self.move(h),a.squeeze(-1)],-1)
        return p+6.*torch.tanh(delta/6.)

def frozen_logits(base,obs,la,z,r,g,hidden):
    cond=base._encode_cond(z,r,g)
    x,y,raw,_=base._encode_entities(obs,la,cond)
    out,h=base.actor_gru(x.unsqueeze(0),hidden)
    return base._apply_skill_adapters_and_heads(base.actor_ln_gru(out[0]),z,cond,y,raw),h

def inputs(base,obs,la,goal,extra,info):
    n=obs.shape[1]
    targets=obs[:,:,4:4+n*9].reshape(len(obs),n,n,9)
    self_in=torch.cat([goal,obs[:,:,-7:],base._summarize_last_act(la),extra],-1)
    return self_in,torch.cat([targets,info],-1)
