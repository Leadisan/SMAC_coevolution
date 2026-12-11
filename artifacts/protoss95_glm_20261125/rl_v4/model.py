"""Team-latent recurrent PPO over the read-only Schema-3 actor/critic.

The discrete variable is a shared conditioning input, not an action label.
K=0 delegates exactly to the previous implementation and keeps all weight keys.
Actor and critic conditioning parameters are independent. This is Latent-PPO,
not a reproduction of MAVEN or PGA-ME.
"""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import configure_runtime, output_path
configure_runtime()

import numpy as np
import torch
from torch import nn
from rl_v3.model import (Config as BaseConfig, ActorCritic as BaseModel,
                         masked_values, masked_mean)
from rl_v3.numpy_inference import ARCH as BASE_ARCH, VERSION, feature_dims, feature_schema

ARCH = 'latent_edge_entity_pointer_dual_gru_public_critic'


@dataclass(frozen=True)
class Config(BaseConfig):
    num_latents: int = 0
    latent_init_scale: float = 0.05
    latent_init_seed: int = 0
    compute_dtype: str = 'float64'

    def __post_init__(self):
        super().__post_init__()
        if type(self.num_latents) is not int or self.num_latents < 0:
            raise ValueError('num_latents must be a nonnegative integer')
        if not math.isfinite(self.latent_init_scale) or self.latent_init_scale < 0:
            raise ValueError('latent_init_scale must be finite and nonnegative')
        if self.num_latents > self.hidden_dim:
            raise ValueError('orthogonal latent rows require num_latents <= hidden_dim')
        if self.num_latents > 1 and self.latent_init_scale == 0:
            raise ValueError('multiple latents require nonzero initialization scale')
        if type(self.latent_init_seed) is not int:
            raise ValueError('latent_init_seed must be an integer')
        if self.compute_dtype != 'float64':
            raise ValueError('portable latent inference uses float64 accumulation')


def config_dict(config):
    """K=0 exports retain the original Schema-3 metadata, including feature ABI."""
    values = asdict(config)
    if config.num_latents == 0:
        return {f.name: values[f.name] for f in fields(BaseConfig)}
    return values


class ActorCritic(BaseModel):
    def __init__(self, config=Config()):
        if not isinstance(config, Config):
            config = Config(**asdict(config))
        super().__init__(config)
        if config.num_latents:
            # Creating/initializing these layers does not consume the caller's RNG.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.latent_init_seed)
                self.actor_latent = nn.Embedding(config.num_latents, config.hidden_dim)
                self.critic_latent = nn.Embedding(config.num_latents, config.hidden_dim)
                nn.init.orthogonal_(self.actor_latent.weight, gain=config.latent_init_scale)
                nn.init.orthogonal_(self.critic_latent.weight, gain=config.latent_init_scale)

    def _latent(self, batch):
        if 'latent_z' not in batch:
            raise ValueError('K>0 policy requires latent_z [B,T]')
        z = batch['latent_z']
        if z.dtype not in (torch.int32, torch.int64) or z.shape != batch['valid'].shape:
            raise ValueError('latent_z must be an integer [B,T] tensor')
        valid = batch['valid'].bool()
        if torch.any(valid & ((z < 0) | (z >= self.config.num_latents))):
            raise ValueError('latent_z out of range on a valid step')
        return torch.where(valid, z, 0).long()

    def forward(self, batch, hidden=None, critic_hidden=None):
        if not self.config.num_latents:
            return super().forward(batch, hidden, critic_hidden)
        if self.memory.weight_ih.dtype != torch.float64:
            # Float32 learned parameters/checkpoints, float64 portable arithmetic.
            # Gradients traverse these casts back to the original parameters.
            # Explicitly keep returned recurrent carries in float64: rounding them
            # at every online step would differ from whole-sequence replay.
            parameters = {k: p.to(torch.float64) for k, p in self.named_parameters()}
            converted = {k: v.to(torch.float64) if v.is_floating_point() else v
                         for k, v in batch.items()}
            args = (converted, hidden.to(torch.float64) if hidden is not None else None,
                    critic_hidden.to(torch.float64) if critic_hidden is not None else None)
            return torch.func.functional_call(self, parameters, args, strict=False)
        z = self._latent(batch)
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
        actor = masked_values(actor + self.actor_latent(z).unsqueeze(-2), live)
        critic = masked_values(critic + self.critic_latent(z).unsqueeze(-2), live)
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
    return ActorCritic(Config(**dict(config)))


def load_checkpoint(path, device='cpu', num_latents=None, latent_init_scale=.05, seed=0):
    """Load either format; K=0 -> K>0 is an explicit, reproducible warm start.

    Returns (model, saved_payload). Payload config/state_dict describe the loaded
    model, and source_config records the original when a warm start was requested.
    The source checkpoint is never rewritten.
    """
    path = Path(path)
    if path.suffix == '.npz':
        from .numpy_inference import NumpyLatentPolicy
        policy = NumpyLatentPolicy.load(path)
        saved = dict(config=policy.metadata['config'],
                     state_dict={k: torch.from_numpy(v.copy()) for k, v in policy.w.items()}, training={})
    else:
        saved = torch.load(path, map_location='cpu', weights_only=True)
    source = dict(saved['config'])
    if source.get('schema_version') != VERSION:
        raise ValueError('Latent-PPO requires a Schema-3 checkpoint')
    old_k = source.get('num_latents', 0)
    target_k = old_k if num_latents is None else num_latents
    if old_k != target_k and old_k != 0:
        raise ValueError('cannot resize or remove an existing latent codebook')
    config = dict(source)
    if old_k != target_k:
        config.update(num_latents=target_k, latent_init_scale=latent_init_scale, latent_init_seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = model_from_config(config)
    if old_k == target_k:
        model.load_state_dict(saved['state_dict'], strict=True)
    else:
        missing, unexpected = model.load_state_dict(saved['state_dict'], strict=False)
        if set(missing) != {'actor_latent.weight', 'critic_latent.weight'} or unexpected:
            raise ValueError('warm start must preserve the complete Schema-3 trunk')
    model.to(device)
    payload = dict(saved)
    payload.update(source_config=source, config=config_dict(model.config), state_dict=model.state_dict())
    return model, payload


def export_numpy(model, path):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = config_dict(model.config)
    meta = dict(arch=ARCH if model.config.num_latents else BASE_ARCH, version=VERSION,
                latent_schema_version=1, config=config, feature_dims=feature_dims(model.config.race),
                feature_schema=feature_schema(race=model.config.race))
    weights = {name: value.detach().cpu().float().numpy() for name, value in model.state_dict().items()}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as fp:
            temporary = Path(fp.name)
            np.savez(fp, **weights, metadata=np.asarray(json.dumps(meta, sort_keys=True)))
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return path


def save_checkpoint(model, path, training=None, optimizer=None, **extra):
    path = output_path(path)
    if path.suffix != '.pt':
        raise ValueError('checkpoint path must end with .pt')
    np_path = path.with_suffix('.npz')
    if path.exists() or np_path.exists():
        raise FileExistsError('checkpoint outputs are immutable')
    reserved = {'config', 'state_dict', 'training', 'optimizer_state', 'numpy_sha256'}
    if reserved.intersection(extra):
        raise ValueError('extra state cannot override checkpoint metadata')
    path.parent.mkdir(parents=True, exist_ok=True)
    export_numpy(model, np_path)
    payload = dict(extra, config=config_dict(model.config), state_dict=model.state_dict(),
                   training=training or {}, numpy_sha256=hashlib.sha256(np_path.read_bytes()).hexdigest())
    if optimizer is not None:
        payload['optimizer_state'] = optimizer.state_dict()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as fp:
            temporary = Path(fp.name)
            torch.save(payload, fp)
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return np_path


@dataclass(frozen=True)
class CTDEConfig:
    """Training-only state-value architecture; never part of the actor ABI."""
    state_dim: int
    hidden_dim: int = 128
    num_latents: int = 0
    latent_dim: int = 16

    def __post_init__(self):
        for key in ('state_dim', 'hidden_dim', 'latent_dim'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError('CTDE ' + key + ' must be a positive integer')
        if type(self.num_latents) is not int or self.num_latents < 0:
            raise ValueError('CTDE num_latents must be a nonnegative integer')


class CTDECritic(nn.Module):
    """Independent recurrent centralized critic, used only by the learner.

    This module is deliberately not registered under ActorCritic. Native state
    tensors cannot become policy inputs, model.state_dict keys or NPZ weights by
    attaching/using this class. The optional latent embedding belongs exclusively
    to this critic. A zero output head makes first-use values calibrated to zero
    before optional return fitting rather than arbitrary random estimates.
    """
    def __init__(self, config):
        super().__init__()
        if isinstance(config, dict):
            config = CTDEConfig(**config)
        if not isinstance(config, CTDEConfig):
            raise TypeError('CTDECritic requires CTDEConfig or its dictionary')
        self.config = config
        self.norm = nn.LayerNorm(config.state_dim)
        extra = config.latent_dim if config.num_latents else 0
        self.latent = nn.Embedding(config.num_latents, config.latent_dim) if extra else None
        self.input = nn.Linear(config.state_dim + extra, config.hidden_dim)
        self.feature = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.memory = nn.GRUCell(config.hidden_dim, config.hidden_dim)
        self.value = nn.Linear(config.hidden_dim, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, ctde_state, valid, reset=None, latent_z=None, hidden=None):
        if ctde_state.ndim != 3 or ctde_state.shape[-1] != self.config.state_dim:
            raise ValueError('CTDE expects [B,T,state_dim]')
        batch, length, _ = ctde_state.shape
        if batch < 1 or length < 1:
            raise ValueError('CTDE requires a nonempty sequence')
        if valid.dtype != torch.bool or valid.shape != (batch, length):
            raise ValueError('CTDE valid must be boolean [B,T]')
        if not ctde_state.is_floating_point() or not torch.isfinite(ctde_state[valid]).all():
            raise ValueError('CTDE valid state must contain finite floating values')
        if reset is None:
            reset = torch.zeros_like(valid)
        if reset.dtype != torch.bool or reset.shape != valid.shape:
            raise ValueError('CTDE reset must be boolean [B,T]')
        if ctde_state.device != self.input.weight.device or valid.device != ctde_state.device or reset.device != ctde_state.device:
            raise ValueError('CTDE inputs and parameters must be on the same device')
        safe = torch.where(valid[..., None], ctde_state, 0.).to(self.input.weight.dtype)
        encoded = self.norm(safe)
        if self.config.num_latents:
            if (latent_z is None or latent_z.shape != valid.shape
                    or latent_z.dtype not in (torch.int32, torch.int64)
                    or latent_z.device != ctde_state.device):
                raise ValueError('CTDE latent must be integer [B,T] on the input device')
            if torch.any(valid & ((latent_z < 0) | (latent_z >= self.config.num_latents))):
                raise ValueError('CTDE latent out of range')
            latent = self.latent(torch.where(valid, latent_z, 0).long())
            encoded = torch.cat((encoded, latent), -1)
        encoded = torch.tanh(self.feature(torch.tanh(self.input(encoded))))
        if hidden is None:
            hidden = encoded.new_zeros((batch, self.config.hidden_dim))
        if hidden.shape != (batch, self.config.hidden_dim) or not torch.isfinite(hidden).all():
            raise ValueError('CTDE hidden must be finite [B,H]')
        if hidden.device != encoded.device:
            raise ValueError('CTDE hidden is on a different device')
        hidden = hidden.to(encoded.dtype)
        values, states = [], []
        for t in range(length):
            prior = torch.where(reset[:, t, None], 0., hidden)
            candidate = self.memory(encoded[:, t], prior)
            hidden = torch.where(valid[:, t, None], candidate, hidden)
            states.append(torch.where(valid[:, t, None], hidden, 0.))
            values.append(torch.where(valid[:, t], self.value(hidden).squeeze(-1), 0.))
        return dict(values=torch.stack(values, 1), hidden_sequence=torch.stack(states, 1),
                    final_hidden=hidden)
