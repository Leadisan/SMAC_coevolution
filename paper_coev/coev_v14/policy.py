"""A fresh skill scores primitive actions in the public observation frame."""
import torch
from torch import nn
from paper_coev.coev_v10.policy import frozen_logits

# Channels 0..39 retain V13 semantics. The frozen V11 opening uses 0..31.
# The final 24 encode public team relations and action-conditioned history.
DIM = 64


class Option(nn.Module):
    """Shared across the assigned members. Initialize to the frozen greedy controller."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM + 1, 64), nn.SiLU(),
            nn.Linear(64, 48), nn.SiLU(),
            nn.Linear(48, 1, bias=False),
        )
        self.skip = nn.Linear(DIM + 1, 1, bias=False)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, x, p):
        z = torch.cat([x, p.clamp_min(-4).unsqueeze(-1) / 2.], dim=-1)
        delta = (self.skip(z) + self.net(z)).squeeze(-1)
        return p + 9. * torch.tanh(delta / 9.)


def prior(logits, avail):
    """Explore legal alternatives with bounded prior logit gaps."""
    raw = logits.masked_fill(avail < .5, -1e9)
    gaps = ((raw - raw.amax(-1, keepdim=True)) * .27).clamp_min(-2.)
    return gaps.masked_fill(avail < .5, -1e9)
