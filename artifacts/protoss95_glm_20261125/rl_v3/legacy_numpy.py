"""Portable NumPy implementation of the entity actor and public critic; no PyTorch dependency."""
import json
import math

import numpy as np

if __package__:
    from . import features
else:
    import features

ALLY_DIM, ENEMY_DIM = features.ALLY_DIM, features.ENEMY_DIM
SUMMARY_DIM, GLOBAL_DIM = features.SUMMARY_DIM, features.GLOBAL_DIM
BASE_COLUMNS = [i for i, name in enumerate(features.SUMMARY_FIELDS) if name.startswith('prev_base_')]

ARCH = 'entity_pointer_gru_public_critic'
VERSION = 2


def feature_dims():
    return dict(allies=ALLY_DIM, enemies=ENEMY_DIM, summary=SUMMARY_DIM, context=GLOBAL_DIM)


def feature_schema(version=VERSION):
    schema = dict(allies=list(features.ALLY_FIELDS), enemies=list(features.ENEMY_FIELDS),
                  summary=list(features.SUMMARY_FIELDS), context=list(features.GLOBAL_FIELDS),
                  units=features.UNIT_COUNT, actions=features.ACTION_COUNT)
    if version == 2:
        schema.update(ally_roles=['none', 'A', 'B', 'protected_teammate'],
                      protected_mask='protected ally, including A or B',
                      enemy_roles=['none', 'bound_target'])
    return schema


def binding_widths(version):
    """Ordered input columns from v1 stay in place across the v2 binding extension."""
    if version not in (1, 2):
        raise ValueError("unsupported binding schema")
    ally = ALLY_DIM + SUMMARY_DIM + GLOBAL_DIM + (3 if version == 1 else 5)
    foe = ENEMY_DIM + (version == 2)
    return {p + name + '.weight': width for p in ('actor_encoder.', 'critic_encoder.')
            for name, width in (('friendly', ally), ('enemy', foe))}


def _weight_shapes(h, version):
    shapes = {}

    def linear(name, out, inp, bias=True):
        shapes[name + '.weight'] = (out, inp)
        if bias:
            shapes[name + '.bias'] = (out,)

    widths = binding_widths(version)
    for p in ('actor_encoder.', 'critic_encoder.'):
        linear(p + 'friendly', h, widths[p + 'friendly.weight'])
        linear(p + 'enemy', h, widths[p + 'enemy.weight'])
        linear(p + 'previous_targets', h, 2*h, False)
        linear(p + 'mix', h, 3*h)
        for attn in ('team_attn.', 'enemy_attn.'):
            for proj in ('query', 'key', 'value'):
                linear(p + attn + proj, h, h, False)
    for side in ('ih', 'hh'):
        shapes['memory.weight_' + side] = (3*h, h)
        shapes['memory.bias_' + side] = (3*h,)
    linear('basic_action', 6, h)
    linear('attack_query', h, h)
    linear('attack_key', h, h)
    linear('termination', 1, 3*h)
    linear('critic_readout', h, 2*h)
    linear('value', 1, h)
    return shapes


def _mask(x, active):
    return np.where(active[..., None], x, np.float32(0.))


def _mean(x, active):
    size = np.maximum(1, active.sum(-1, keepdims=True)).astype(np.float32)
    return _mask(x, active).sum(axis=-2) / size


class NumpyPolicy:
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            metadata = json.loads(d['metadata'].item())
            version = metadata.get('version')
            if (metadata.get('arch') != ARCH or type(version) is not int or version not in (1, VERSION)
                    or metadata.get('feature_dims') != feature_dims()
                    or metadata.get('feature_schema') != feature_schema(version)
                    or metadata['config'].get('schema_version', 1) != version):
                raise ValueError("incompatible rl_v3 model architecture or feature schema")
            h = metadata['config']['hidden_dim']
            if type(h) is not int or h < 1 or type(metadata['config'].get('use_base_history')) is not bool:
                raise ValueError("invalid hidden size or missing deployment mode")
            shapes = _weight_shapes(h, version)
            if set(d.files) != set(shapes) | {'metadata'}:
                raise ValueError("incompatible rl_v3 weight keys")
            weights = {}
            for name, shape in shapes.items():
                x = d[name]
                if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError(f"invalid rl_v3 weight {name}")
                weights[name] = x
            if version == 1:
                for name, columns in binding_widths(VERSION).items():
                    old = weights[name]
                    weights[name] = np.pad(old, ((0, 0), (0, columns - old.shape[1])))
        return cls(h, weights, metadata)

    def __init__(self, hidden_dim, weights, metadata):
        self.hidden_dim = hidden_dim
        self.w = weights
        self.metadata = metadata
        self.use_base_history = metadata['config']['use_base_history']
        self.scale = np.float32(math.sqrt(hidden_dim))

    def _linear(self, name, x, bias=True):
        out = x @ self.w[name + '.weight'].T
        if bias:
            out += self.w[name + '.bias']
        return out

    def _attention(self, name, query, tokens, visible):
        q = self._linear(name + '.query', query, False)
        k = self._linear(name + '.key', tokens, False)
        scores = (q @ k.swapaxes(-1, -2)) / self.scale
        mask = visible[..., None, :]
        scores = np.where(mask, scores, np.float32(-1e9))
        positive = np.exp(scores - scores.max(-1, keepdims=True))
        weights = np.where(mask, positive / positive.sum(-1, keepdims=True), np.float32(0.))
        return weights @ self._linear(name + '.value', tokens, False)

    def _encoder(self, name, unit_input, foe_input, live, visible, batch, history):
        enemy = _mask(np.tanh(self._linear(name + '.enemy', foe_input)), visible)
        targets = []
        for key in ('prev_base_action', 'prev_exec_action'):
            if key not in batch or (key == 'prev_base_action' and not self.use_base_history):
                targets.append(np.zeros_like(enemy))
                continue
            index = np.asarray(batch[key], dtype=np.int64) - 6
            in_range = (index >= 0) & (index < enemy.shape[-2])
            index = np.clip(index, 0, enemy.shape[-2] - 1)
            known = history & in_range & np.take_along_axis(visible, index, axis=-1)
            chosen = np.take_along_axis(enemy, index[..., None], axis=-2)
            targets.append(_mask(chosen, known))
        prior = self._linear(name + '.previous_targets', np.concatenate(targets, -1), False)
        allies = _mask(np.tanh(self._linear(name + '.friendly', unit_input) + prior), live)
        team = self._attention(name + '.team_attn', allies, allies, live)
        opponents = self._attention(name + '.enemy_attn', allies, enemy, visible)
        mixed = np.tanh(self._linear(name + '.mix', np.concatenate((allies, team, opponents), axis=-1)))
        return _mask(mixed, live), enemy

    def _gru(self, x, prior):
        iw = x @ self.w['memory.weight_ih'].T + self.w['memory.bias_ih']
        hw = prior @ self.w['memory.weight_hh'].T + self.w['memory.bias_hh']
        ir, iz, inn = np.split(iw, 3, axis=-1)
        hr, hz, hn = np.split(hw, 3, axis=-1)
        # Clipping changes float32 sigmoid by less than 1e-34 and avoids overflow.
        reset = 1. / (1. + np.exp(-np.clip(ir + hr, -80., 80.)))
        update = 1. / (1. + np.exp(-np.clip(iz + hz, -80., 80.)))
        proposal = np.tanh(inn + reset * hn)
        return (1. - update) * proposal + update * prior

    def forward(self, batch, hidden=None):
        """Full sequences, identical input/output shapes to ActorCritic.forward."""
        valid = np.asarray(batch['valid'], bool)
        live = np.asarray(batch['alive'], bool) & valid[..., None]
        visible = np.asarray(batch['enemy_mask'], bool) & valid[..., None]
        reset = np.asarray(batch['reset'], bool)
        roles = np.where(live, np.asarray(batch['roles'], dtype=np.int64), 0)
        if np.any((roles < 0) | (roles > 3)):
            raise ValueError("live roles must be 0, 1, 2 or 3")
        B, T, N = live.shape
        if T == 0 or N != 5:
            raise ValueError("expected at least one step and five ally slots")
        H = self.hidden_dim
        if hidden is None:
            hidden = np.zeros((B, N, H), dtype=np.float32)
        else:
            hidden = np.asarray(hidden, dtype=np.float32)
            if hidden.shape != (B, N, H):
                raise ValueError("hidden must have shape [B,5,H]")
        g = np.broadcast_to(np.asarray(batch['global'], np.float32)[..., None, :], (B, T, N, GLOBAL_DIM))
        summary = np.asarray(batch['summary'], np.float32)
        if not self.use_base_history:
            summary = summary.copy()
            summary[..., BASE_COLUMNS] = 0.
        protected = np.asarray(batch.get('protected_mask', np.zeros_like(live)), dtype=np.float32)
        bound = np.asarray(batch.get('enemy_roles', np.zeros_like(visible)), dtype=np.float32)
        unit = _mask(np.concatenate((np.asarray(batch['allies'], np.float32), summary, g,
                                     np.eye(4, dtype=np.float32)[roles], protected[..., None]), axis=-1), live)
        foes = _mask(np.concatenate((np.asarray(batch['enemies'], np.float32), bound[..., None]), -1), visible)
        history = live & ~reset & (np.asarray(batch['summary'])[..., 0] > .5)
        actor, enemy = self._encoder('actor_encoder', unit, foes, live, visible, batch, history)
        sequence = np.empty((B, T, N, H), dtype=np.float32)
        for t in range(T):
            prior = _mask(hidden, live[:, t] & ~reset[:, t])
            new = _mask(self._gru(actor[:, t], prior), live[:, t])
            sequence[:, t] = new
            hidden = np.where(valid[:, t, None, None], new, hidden)
        attacks = (self._linear('attack_query', sequence)
                   @ self._linear('attack_key', enemy).swapaxes(-1, -2)) / self.scale
        logits = np.concatenate((self._linear('basic_action', sequence), attacks), axis=-1)
        legal = np.array(batch['legal'], dtype=bool, copy=True)
        legal[..., 6:] &= visible[..., None, :]
        logits = np.where(legal & live[..., None], logits, np.float32(-1e9))
        logits[..., 0] = np.where(live, logits[..., 0], np.float32(0.))
        pair = np.concatenate((_mean(sequence, live), _mean(sequence, live & (roles == 1)),
                               _mean(sequence, live & (roles == 2))), axis=-1)
        termination = self._linear('termination', pair)[..., 0]
        critic, foe = self._encoder('critic_encoder', unit, foes, live, visible, batch, history)
        state = np.concatenate((_mean(critic, live), _mean(foe, visible)), axis=-1)
        values = self._linear('value', np.tanh(self._linear('critic_readout', state)))[..., 0]
        return dict(logits=logits, values=np.where(valid, values, np.float32(0.)), hidden=sequence,
                    final_hidden=hidden, termination_logits=np.where(valid, termination, np.float32(0.)))

    def step(self, batch, hidden=None):
        """One batched frame: logits [B,5,11], values/termination [B], both hiddens [B,5,H]."""
        keys = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive', 'enemy_mask', 'reset',
                'valid', 'roles')
        keys += tuple(k for k in ('prev_base_action', 'prev_exec_action', 'enemy_roles', 'protected_mask') if k in batch)
        result = self.forward({key: np.expand_dims(batch[key], axis=1) for key in keys}, hidden)
        frame = {key: (x if key == 'final_hidden' else x[:, 0]) for key, x in result.items()}
        frame['hidden'] = result['final_hidden']
        return frame
