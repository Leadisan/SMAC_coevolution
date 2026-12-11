"""Public-observation actor with shared entity encoders, a per-unit GRU and target pointers."""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile

if not __package__:
    from paths import configure_runtime
    configure_runtime()

import numpy as np
import torch
from torch import nn

if __package__:
    from .features import ALLY_DIM, ENEMY_DIM, GLOBAL_DIM, SUMMARY_DIM
    from .legacy_numpy import ARCH, VERSION, BASE_COLUMNS, binding_widths, feature_dims, feature_schema
    from .paths import output_path
else:
    from features import ALLY_DIM, ENEMY_DIM, GLOBAL_DIM, SUMMARY_DIM
    from legacy_numpy import ARCH, VERSION, BASE_COLUMNS, binding_widths, feature_dims, feature_schema
    from paths import output_path


@dataclass(frozen=True)
class Config:
    hidden_dim: int = 64
    use_base_history: bool = False
    schema_version: int = VERSION

    def __post_init__(self):
        if type(self.hidden_dim) is not int or self.hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if type(self.use_base_history) is not bool:
            raise ValueError("use_base_history must be a boolean")
        if self.schema_version != VERSION:
            raise ValueError("new models require the current binding schema")


def masked_values(x, mask):
    return torch.where(mask.unsqueeze(-1), x, 0.)


def masked_mean(x, mask):
    return masked_values(x, mask).sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)


class Attention(nn.Module):
    """A shared, single-head scaled dot-product attention over an unordered entity set."""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.scale = math.sqrt(dim)

    def forward(self, query, entities, visible):
        score = self.query(query) @ self.key(entities).transpose(-1, -2) / self.scale
        scores = score.masked_fill(~visible.unsqueeze(-2), -1e9)
        weights = torch.softmax(scores, dim=-1).masked_fill(~visible.unsqueeze(-2), 0.)
        return weights @ self.value(entities)


class EntityEncoder(nn.Module):
    def __init__(self, dim, use_base_history):
        super().__init__()
        self.use_base_history = use_base_history
        self.friendly = nn.Linear(ALLY_DIM + SUMMARY_DIM + GLOBAL_DIM + 5, dim)
        self.enemy = nn.Linear(ENEMY_DIM + 1, dim)
        self.previous_targets = nn.Linear(2 * dim, dim, bias=False)
        self.team_attn = Attention(dim)
        self.enemy_attn = Attention(dim)
        self.mix = nn.Linear(3 * dim, dim)

    def forward(self, batch, live, visible):
        context = batch['global'].unsqueeze(-2).expand(*live.shape, -1)
        roles = torch.where(live, batch['roles'].long(), 0)
        role_features = nn.functional.one_hot(roles, 4).to(batch['allies'].dtype)
        protected = batch.get('protected_mask')
        bound = batch.get('enemy_roles')
        protected = (torch.zeros_like(live) if protected is None else protected).to(role_features.dtype)
        bound = (torch.zeros_like(visible) if bound is None else bound).to(batch['enemies'].dtype)
        summary = batch['summary']
        if not self.use_base_history:
            summary = summary.clone()
            summary[..., BASE_COLUMNS] = 0.
        unit_input = torch.cat((batch['allies'], summary, context, role_features, protected.unsqueeze(-1)), -1)
        # Mask before projection as well as after, so even NaNs in dead slots cannot leak.
        enemy_input = torch.cat((batch['enemies'], bound.unsqueeze(-1)), -1)
        enemy = masked_values(torch.tanh(self.enemy(masked_values(enemy_input, visible))), visible)
        # An attack ID is a pointer to a currently visible entity, never a numeric feature.
        # This makes the identity available to teammates in their subsequent self-attention.
        history = live & ~batch['reset'].bool() & (batch['summary'][..., 0] > .5)
        targets = []
        for key in ('prev_base_action', 'prev_exec_action'):
            if key not in batch or (key == 'prev_base_action' and not self.use_base_history):
                targets.append(torch.zeros_like(enemy))
                continue
            index = batch[key].long() - 6
            in_range = (index >= 0) & (index < enemy.shape[-2])
            index = index.clamp(0, enemy.shape[-2] - 1)
            known = history & in_range & visible.gather(-1, index)
            chosen = enemy.gather(-2, index.unsqueeze(-1).expand(*index.shape, enemy.shape[-1]))
            targets.append(masked_values(chosen, known))
        prior = self.previous_targets(torch.cat(targets, dim=-1))
        unit = masked_values(torch.tanh(self.friendly(masked_values(unit_input, live)) + prior), live)
        teammates = self.team_attn(unit, unit, live)
        opponents = self.enemy_attn(unit, enemy, visible)
        mixed = torch.tanh(self.mix(torch.cat((unit, teammates, opponents), -1)))
        return masked_values(mixed, live), enemy


class ActorCritic(nn.Module):
    """All inputs include [B,T]. The actor alone carries hidden state, independently per ally."""
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        dim = config.hidden_dim
        self.actor_encoder = EntityEncoder(dim, config.use_base_history)
        self.memory = nn.GRUCell(dim, dim)
        self.basic_action = nn.Linear(dim, 6)
        self.attack_query = nn.Linear(dim, dim)
        self.attack_key = nn.Linear(dim, dim)
        self.termination = nn.Linear(3 * dim, 1)

        # The critic has no shared trunk, receives public features and is causal per frame.
        self.critic_encoder = EntityEncoder(dim, config.use_base_history)
        self.critic_readout = nn.Linear(2 * dim, dim)
        self.value = nn.Linear(dim, 1)

    def forward(self, batch, hidden=None):
        valid = batch['valid'].bool()
        live = batch['alive'].bool() & valid.unsqueeze(-1)
        visible = batch['enemy_mask'].bool() & valid.unsqueeze(-1)
        reset = batch['reset'].bool()
        batch_size, steps, units = live.shape
        dim = self.config.hidden_dim
        if steps == 0 or units != 5:
            raise ValueError("expected at least one time step and five ally slots")
        if hidden is None:
            hidden = batch['allies'].new_zeros((batch_size, units, dim))
        elif hidden.shape != (batch_size, units, dim):
            raise ValueError("hidden must have shape [B,5,H]")
        actor, enemy = self.actor_encoder(batch, live, visible)
        history = []
        for t in range(steps):
            prior = masked_values(hidden, live[:, t] & ~reset[:, t])
            new = self.memory(actor[:, t].reshape(-1, dim), prior.reshape(-1, dim))
            new = masked_values(new.reshape(batch_size, units, dim), live[:, t])
            # A padding frame yields zero visible output and leaves the carry unmodified.
            hidden = torch.where(valid[:, t, None, None], new, hidden)
            history.append(new)
        sequence = torch.stack(history, dim=1)
        attacks = self.attack_query(sequence) @ self.attack_key(enemy).transpose(-1, -2) / math.sqrt(dim)
        logits = torch.cat((self.basic_action(sequence), attacks), dim=-1)
        available = batch['legal'].bool()
        legal = torch.cat((available[..., :6], available[..., 6:] & visible.unsqueeze(-2)), -1)
        logits = logits.masked_fill(~(legal & live.unsqueeze(-1)), -1e9)
        first = torch.where(live, logits[..., 0], 0.)
        logits = torch.cat((first.unsqueeze(-1), logits[..., 1:]), -1)
        pooled = masked_mean(sequence, live)
        roles = batch['roles']
        pair = torch.cat((pooled, masked_mean(sequence, live & (roles == 1)),
                          masked_mean(sequence, live & (roles == 2))), dim=-1)
        termination = self.termination(pair).squeeze(-1)
        critic, foe = self.critic_encoder(batch, live, visible)
        state = torch.cat((masked_mean(critic, live), masked_mean(foe, visible)), dim=-1)
        values = self.value(torch.tanh(self.critic_readout(state))).squeeze(-1)
        return dict(logits=logits, values=torch.where(valid, values, 0.), hidden=sequence,
                    final_hidden=hidden, termination_logits=torch.where(valid, termination, 0.))


def upgrade_state_dict(state_dict, source_version=None):
    """Return v2 weights, adding zero input columns to both encoders of a v1 .pt."""
    legacy, current = binding_widths(1), binding_widths(VERSION)
    widths = {k: state_dict[k].shape[-1] for k in current}
    if widths == current and source_version in (None, VERSION):
        return state_dict
    if widths != legacy or source_version not in (None, 1):
        raise ValueError("incompatible state dict and binding schema")
    result = state_dict.copy()
    for key, width in current.items():
        result[key] = nn.functional.pad(state_dict[key], (0, width - legacy[key]))
    return result


def export_numpy(model, path):
    """Atomically write one portable inference bundle. Works with CPU and CUDA models."""
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(arch=ARCH, version=VERSION, config=asdict(model.config), feature_dims=feature_dims(),
                feature_schema=feature_schema())
    weights = {name: value.detach().cpu().float().numpy() for name, value in model.state_dict().items()}
    with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as fp:
        temporary = Path(fp.name)
    try:
        with temporary.open('wb') as fp:
            np.savez(fp, **weights, metadata=np.asarray(json.dumps(meta, sort_keys=True)))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
