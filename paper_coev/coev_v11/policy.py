"""A fresh, shared per-role network scores every legal primitive. No scripted primitive actions."""
import torch
from torch import nn
from paper_coev.coev_v10.policy import frozen_logits
DIM=32

class Option(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIM+1,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1,bias=False))
        self.skip=nn.Linear(DIM+1,1,bias=False)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.net[-1].weight)
    def forward(self,x,p):
        z=torch.cat([x,p.clamp_min(-4).unsqueeze(-1)/2.],dim=-1)
        v=(self.skip(z)+self.net(z)).squeeze(-1)
        return p+9.*torch.tanh(v/9.)

def prior(logits,avail):
    raw=logits.masked_fill(avail<.5,-1e9)
    return ((raw-raw.amax(-1,keepdim=True))*.27).clamp_min(-2.).masked_fill(avail<.5,-1e9)
