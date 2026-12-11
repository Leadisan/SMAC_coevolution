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
    """Checkpointable EMA moments, updated once per training generation.

    The second moment is E[error**2], not error variance. Keeping both permits
    explicit legacy centered normalization without changing its arithmetic.
    """
    def __init__(self, decay=.8):
        super().__init__()
        if not 0. <= decay < 1.:
            raise ValueError('normalizer decay must be in [0,1)')
        self.decay = float(decay)
        self.register_buffer('mean', torch.zeros((), dtype=torch.float64))
        self.register_buffer('variance', torch.ones((), dtype=torch.float64))
        self.register_buffer('second_moment', torch.ones((), dtype=torch.float64))
        self.register_buffer('updates', torch.zeros((), dtype=torch.int64))
        self.migrated_legacy_state = False

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + 'second_moment'
        if key not in state_dict:
            mean, variance = state_dict.get(prefix+'mean'), state_dict.get(prefix+'variance')
            if (torch.is_tensor(mean) and torch.is_tensor(variance)
                    and mean.shape == variance.shape == torch.Size([])
                    and torch.isfinite(mean).all() and torch.isfinite(variance).all()
                    and bool(variance >= 0)):
                # Existing G-7 checkpoints already tracked the mixture variance;
                # this is an exact reconstruction of their raw second moment.
                state_dict[key] = variance.double() + mean.double().square()
                self.migrated_legacy_state = True
        for name in ('mean', 'variance', 'second_moment', 'updates'):
            value = state_dict.get(prefix+name)
            if value is not None and (not torch.is_tensor(value) or value.shape != torch.Size([])
                    or not torch.isfinite(value).all()
                    or (name != 'mean' and bool(value < 0))):
                error_msgs.append('invalid RND normalizer buffer '+prefix+name)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def update(self, values):
        x = values.detach().double()
        if not x.numel() or not torch.isfinite(x).all():
            raise ValueError('normalizer requires finite nonempty errors')
        mean, variance, second = x.mean(), x.var(unbiased=False), x.square().mean()
        if self.updates.item() == 0:
            self.mean.copy_(mean)
            self.variance.copy_(variance)
            self.second_moment.copy_(second)
        else:
            delta = mean - self.mean
            self.variance.copy_(self.decay * self.variance + (1-self.decay)*variance
                                + self.decay*(1-self.decay)*delta.square())
            self.mean.add_((1-self.decay)*delta)
            self.second_moment.mul_(self.decay).add_((1-self.decay)*second)
        self.updates.add_(1)


class RND(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, seed=0, clip=1., decay=.8,
                 normalizer_mode='rms'):
        super().__init__()
        if input_dim < 1 or hidden_dim < 1 or not np.isfinite(clip) or clip <= 0:
            raise ValueError('invalid RND dimensions/clip')
        self.input_dim, self.hidden_dim, self.clip = int(input_dim), int(hidden_dim), float(clip)
        if normalizer_mode not in ('rms', 'centered'):
            raise ValueError('normalizer_mode must be rms or centered')
        self.normalizer_mode = normalizer_mode
        # Initialization cannot consume/change the main policy's random stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.target = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                                        nn.Linear(hidden_dim, hidden_dim))
            self.predictor = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                                           nn.Linear(hidden_dim, hidden_dim))
        self.target.requires_grad_(False)
        self.normalizer = RunningMeanStd(decay)

    def configuration(self):
        """Save with the generation report; loading weights never overrides CLI."""
        return dict(normalizer_mode=self.normalizer_mode, decay=self.normalizer.decay,
                    clip=self.clip, input_dim=self.input_dim, hidden_dim=self.hidden_dim,
                    migrated_legacy_state=self.normalizer.migrated_legacy_state)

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

        The default is raw error / RMS(error), without subtraction of a stale
        historical mean. This project-specific EMA-RMS scheme is not a literal
        reproduction of original RND reward normalization. True zero prediction
        error still earns zero; the normalizer cannot manufacture exploration.
        ``centered`` reproduces G-7 with decay=.99 when explicitly requested.
        Caller excludes padding/muster and never alters evaluation outcomes.
        """
        error = self.errors(x)
        if not torch.isfinite(error).all():
            raise ValueError('nonfinite RND prediction errors')
        if update_stats:
            self.normalizer.update(error)
        if self.normalizer_mode == 'rms':
            normalized = error.double() / (self.normalizer.second_moment + 1e-8).sqrt()
        else:
            normalized = ((error.double() - self.normalizer.mean)
                          / self.normalizer.variance.clamp_min(1e-8).sqrt())
        return normalized.clamp(0., self.clip).float().cpu().numpy()
