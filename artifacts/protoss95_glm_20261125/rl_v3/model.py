"""Schema 3: two edge-aware attention layers and independent recurrent actor/critic."""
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
    from .numpy_inference import ARCH, VERSION, BASE_COLUMNS, feature_dims, feature_schema
    from .paths import output_path
    from . import legacy_model
else:
    from features import ALLY_DIM, ENEMY_DIM, GLOBAL_DIM, SUMMARY_DIM
    from numpy_inference import ARCH, VERSION, BASE_COLUMNS, feature_dims, feature_schema
    from paths import output_path
    import legacy_model

SELF_DIM, ALLY_EDGE_DIM, ENEMY_EDGE_DIM = 13, 5, 8


@dataclass(frozen=True)
class Config:
    hidden_dim: int = 64
    use_base_history: bool = False
    schema_version: int = VERSION
    heads: int = 4
    layers: int = 2
    race: str = 'protoss'

    def __post_init__(self):
        if type(self.hidden_dim) is not int or self.hidden_dim < 4 or self.hidden_dim % self.heads:
            raise ValueError('hidden_dim must be positive and divisible by heads')
        if type(self.use_base_history) is not bool or self.schema_version != VERSION:
            raise ValueError('new models require schema 3 and a boolean history flag')
        if self.race not in ('protoss','zerg'):
            raise ValueError('unsupported model race')
        if self.heads != 4 or self.layers != 2:
            raise ValueError('schema 3 uses exactly four heads and two layers')


def masked_values(x, mask):
    return torch.where(mask.unsqueeze(-1), x, 0.)


def masked_mean(x, mask):
    return masked_values(x, mask).sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)


class Attention(nn.Module):
    """Relative edges affect both per-head scores and values, without slot embeddings."""
    def __init__(self, dim, edge_dim, heads=4):
        super().__init__()
        self.heads, self.part = heads, dim // heads
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.edge_bias = nn.Linear(edge_dim, heads, bias=False)
        self.edge_value = nn.Linear(edge_dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, query, entities, edges, live, visible):
        pair = live.unsqueeze(-1) & visible.unsqueeze(-2)
        edges = masked_values(edges, pair)
        q = self.query(query).unflatten(-1, (self.heads, self.part))
        k = self.key(entities).unflatten(-1, (self.heads, self.part))
        v = self.value(entities).unflatten(-1, (self.heads, self.part))
        score = torch.einsum('...ihd,...jhd->...hij', q, k) / math.sqrt(self.part)
        score = score + self.edge_bias(edges).movedim(-1, -3)
        mask = pair.unsqueeze(-3)
        weights = torch.softmax(score.masked_fill(~mask, -1e9), -1).masked_fill(~mask, 0.)
        ev = self.edge_value(edges).unflatten(-1, (self.heads, self.part))
        mixed = (torch.einsum('...hij,...jhd->...ihd', weights, v) +
                 torch.einsum('...hij,...ijhd->...ihd', weights, ev)).flatten(-2)
        return masked_values(self.output(mixed), live)


class EdgeLayer(nn.Module):
    def __init__(self, dim, heads, enemy_edge_dim=ENEMY_EDGE_DIM):
        super().__init__()
        self.team_attn = Attention(dim, ALLY_EDGE_DIM, heads)
        self.enemy_attn = Attention(dim, enemy_edge_dim, heads)
        self.mix = nn.Linear(3 * dim, dim)

    def forward(self, unit, enemy, batch, live, visible):
        team = self.team_attn(unit, unit, batch['ally_edges'], live, live)
        foes = self.enemy_attn(unit, enemy, batch['enemy_edges'], live, visible)
        return masked_values(torch.tanh(unit + self.mix(torch.cat((unit, team, foes), -1))), live)


class EntityEncoder(nn.Module):
    def __init__(self, dim, use_base_history, heads=4, layers=2, race='protoss'):
        super().__init__()
        self.use_base_history = use_base_history
        self.friendly = nn.Linear(ALLY_DIM + SUMMARY_DIM + GLOBAL_DIM + 5 + (16 if race=='zerg' else SELF_DIM), dim)
        self.enemy = nn.Linear(ENEMY_DIM + 1, dim)
        self.previous_targets = nn.Linear(2 * dim, dim, bias=False)
        self.layers = nn.ModuleList([EdgeLayer(dim, heads, 11 if race=='zerg' else ENEMY_EDGE_DIM) for _ in range(layers)])

    def forward(self, batch, live, visible):
        context = batch['global'].unsqueeze(-2).expand(*live.shape, -1)
        roles = torch.where(live, batch['roles'].long(), 0)
        role_features = nn.functional.one_hot(roles, 4).to(batch['allies'].dtype)
        protected = batch.get('protected_mask', torch.zeros_like(live)).to(role_features.dtype)
        bound = batch.get('enemy_roles', torch.zeros_like(visible)).to(batch['enemies'].dtype)
        summary = batch['summary']
        if not self.use_base_history:
            summary = summary.clone()
            summary[..., BASE_COLUMNS] = 0.
        unit_input = torch.cat((batch['allies'], summary, context, role_features,
                                protected.unsqueeze(-1), batch['self_geometry']), -1)
        enemy_input = torch.cat((batch['enemies'], bound.unsqueeze(-1)), -1)
        enemy = masked_values(torch.tanh(self.enemy(masked_values(enemy_input, visible))), visible)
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
        prior = self.previous_targets(torch.cat(targets, -1))
        unit = masked_values(torch.tanh(self.friendly(masked_values(unit_input, live)) + prior), live)
        for layer in self.layers:
            unit = layer(unit, enemy, batch, live, visible)
        return unit, enemy


class ActorCritic(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.actor_encoder = EntityEncoder(h, config.use_base_history, config.heads, config.layers, config.race)
        self.memory = nn.GRUCell(h, h)
        self.basic_action = nn.Linear(h, 6)
        self.attack_query = nn.Linear(h, h)
        self.attack_key = nn.Linear(h, h)
        self.attack_edge = nn.Linear(11 if config.race=='zerg' else ENEMY_EDGE_DIM, 1, bias=False)
        self.termination = nn.Linear(3 * h, 1)
        self.critic_encoder = EntityEncoder(h, config.use_base_history, config.heads, config.layers, config.race)
        self.critic_readout = nn.Linear(2 * h, h)
        self.critic_memory = nn.GRUCell(h, h)
        self.value = nn.Linear(h, 1)

    def forward(self, batch, hidden=None, critic_hidden=None):
        valid = batch['valid'].bool()
        live = batch['alive'].bool() & valid.unsqueeze(-1)
        visible = batch['enemy_mask'].bool() & valid.unsqueeze(-1)
        reset = batch['reset'].bool()
        B, T, N = live.shape
        H = self.config.hidden_dim
        if T == 0 or N != 5:
            raise ValueError('expected nonempty [B,T,5] episode batch')
        if hidden is None:
            hidden = batch['allies'].new_zeros((B, N, H))
        if critic_hidden is None:
            critic_hidden = batch['allies'].new_zeros((B, H))
        if hidden.shape != (B, N, H) or critic_hidden.shape != (B, H):
            raise ValueError('expected actor hidden [B,5,H] and critic hidden [B,H]')
        actor, enemy = self.actor_encoder(batch, live, visible)
        critic, foe = self.critic_encoder(batch, live, visible)
        pooled = torch.cat((masked_mean(critic, live), masked_mean(foe, visible)), -1)
        state = torch.tanh(self.critic_readout(pooled))
        actors, critics = [], []
        episode_reset = (reset | ~live).all(-1)
        for t in range(T):
            prior = masked_values(hidden, live[:, t] & ~reset[:, t])
            new = self.memory(actor[:, t].reshape(-1, H), prior.reshape(-1, H))
            new = masked_values(new.reshape(B, N, H), live[:, t])
            hidden = torch.where(valid[:, t, None, None], new, hidden)
            actors.append(new)
            prior_value = torch.where(episode_reset[:, t, None], 0., critic_hidden)
            value_state = self.critic_memory(state[:, t], prior_value)
            critic_hidden = torch.where(valid[:, t, None], value_state, critic_hidden)
            critics.append(torch.where(valid[:, t, None], value_state, 0.))
        sequence, critic_sequence = torch.stack(actors, 1), torch.stack(critics, 1)
        attacks = self.attack_query(sequence) @ self.attack_key(enemy).transpose(-1, -2) / math.sqrt(H)
        edges = masked_values(batch['enemy_edges'], live.unsqueeze(-1) & visible.unsqueeze(-2))
        attacks = attacks + self.attack_edge(edges).squeeze(-1)
        logits = torch.cat((self.basic_action(sequence), attacks), -1)
        legal = batch['legal'].bool().clone()
        legal[..., 6:] &= visible.unsqueeze(-2)
        logits = logits.masked_fill(~(legal & live.unsqueeze(-1)), -1e9)
        logits = torch.cat((torch.where(live, logits[..., 0], 0.).unsqueeze(-1), logits[..., 1:]), -1)
        roles = batch['roles']
        pair = torch.cat((masked_mean(sequence, live), masked_mean(sequence, live & (roles == 1)),
                          masked_mean(sequence, live & (roles == 2))), -1)
        termination = self.termination(pair).squeeze(-1)
        values = self.value(critic_sequence).squeeze(-1)
        return dict(logits=logits, values=torch.where(valid, values, 0.), hidden=sequence,
                    final_hidden=hidden, critic_hidden=critic_sequence, final_critic_hidden=critic_hidden,
                    termination_logits=torch.where(valid, termination, 0.))


def model_from_config(config):
    config = dict(config)
    version = config.get('schema_version', 1)
    if version in (1, 2):
        config.pop('schema_version', None)
        return legacy_model.ActorCritic(legacy_model.Config(**config))
    return ActorCritic(Config(**config))


def upgrade_state_dict(state_dict, source_version=None):
    if source_version in (1, 2):
        return legacy_model.upgrade_state_dict(state_dict, source_version)
    if source_version not in (None, VERSION):
        raise ValueError('unsupported model schema')
    return state_dict


def export_numpy(model, path):
    if model.config.schema_version != VERSION:
        return legacy_model.export_numpy(model, path)
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(arch=ARCH, version=VERSION, config=asdict(model.config), feature_dims=feature_dims(model.config.race),
                feature_schema=feature_schema(race=model.config.race))
    weights = {name: value.detach().cpu().float().numpy() for name, value in model.state_dict().items()}
    with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as fp:
        temporary = Path(fp.name)
    try:
        with temporary.open('wb') as fp:
            np.savez(fp, **weights, metadata=np.asarray(json.dumps(meta, sort_keys=True)))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
