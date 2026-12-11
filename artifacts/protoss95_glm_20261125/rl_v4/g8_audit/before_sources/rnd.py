"""PPO+RND on invariant, public relative geometry; never an evaluation reward.

Absolute boundary distances and movement-validity bits are deliberately omitted:
both can change under translation. No entity coordinates, HP, outcomes, action
labels, IDs, seed or time enter this encoder. Attack legality is omitted too.
"""
import numpy as np
import torch
from torch import nn


from .public_geometry import public_relative_features


class RunningMeanStd(nn.Module):
    """Checkpointable exponentially moving scalar moments (not test statistics)."""
    def __init__(self, decay=.99):
        super().__init__()
        if not 0. <= decay < 1.:
            raise ValueError('normalizer decay must be in [0,1)')
        self.decay = float(decay)
        self.register_buffer('mean', torch.zeros((), dtype=torch.float64))
        self.register_buffer('variance', torch.ones((), dtype=torch.float64))
        self.register_buffer('updates', torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def update(self, values):
        x = values.detach().double()
        if not x.numel() or not torch.isfinite(x).all():
            raise ValueError('normalizer requires finite nonempty errors')
        mean, variance = x.mean(), x.var(unbiased=False)
        if self.updates.item() == 0:
            self.mean.copy_(mean)
            self.variance.copy_(variance)
        else:
            delta = mean - self.mean
            self.variance.copy_(self.decay * self.variance + (1-self.decay)*variance
                                + self.decay*(1-self.decay)*delta.square())
            self.mean.add_((1-self.decay)*delta)
        self.updates.add_(1)


class RND(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, seed=0, clip=1., decay=.99):
        super().__init__()
        if input_dim < 1 or hidden_dim < 1 or not np.isfinite(clip) or clip <= 0:
            raise ValueError('invalid RND dimensions/clip')
        self.input_dim, self.hidden_dim, self.clip = int(input_dim), int(hidden_dim), float(clip)
        # Initialization cannot consume/change the main policy's random stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.target = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                                        nn.Linear(hidden_dim, hidden_dim))
            self.predictor = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                                           nn.Linear(hidden_dim, hidden_dim))
        self.target.requires_grad_(False)
        self.normalizer = RunningMeanStd(decay)

    def _tensor(self, x):
        p = next(self.predictor.parameters())
        x = torch.as_tensor(x, dtype=p.dtype, device=p.device)
        if x.shape[-1] != self.input_dim or not torch.isfinite(x).all():
            raise ValueError('invalid RND public input')
        return x

    def errors(self, x):
        x = self._tensor(x)
        with torch.no_grad():
            target = self.target(x)
        return (self.predictor(x) - target).square().mean(-1)

    def loss(self, x):
        return self.errors(x).mean()

    @torch.no_grad()
    def intrinsic(self, x, update_stats=True):
        """Compute once per rollout generation, before predictor updates.

        Rewards are nonnegative, centered/scaled by rolling error statistics and
        capped per step. Caller must exclude padding/muster and must never add
        this to persisted external rewards or evaluation outcomes.
        """
        error = self.errors(x)
        if update_stats:
            self.normalizer.update(error)
        normalized = ((error.double() - self.normalizer.mean)
                      / self.normalizer.variance.clamp_min(1e-8).sqrt())
        return normalized.clamp(0., self.clip).float().cpu().numpy()
