"""Torch-free portable Latent-PPO inference; identical legacy path for K=0."""
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import configure_runtime
configure_runtime()

import numpy as np
from rl_v3.numpy_inference import (NumpyPolicy as BasePolicy, ARCH as BASE_ARCH,
                                   VERSION, _weight_shapes, _mask, _mean, GLOBAL_DIM, BASE_COLUMNS, feature_dims, feature_schema)

ARCH = 'latent_edge_entity_pointer_dual_gru_public_critic'


class NumpyLatentPolicy(BasePolicy):
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(d['metadata'].item())
            config = meta.get('config', {})
            k = config.get('num_latents', 0)
            if type(k) is not int or k < 0:
                raise ValueError('invalid num_latents')
            if k == 0:
                old = BasePolicy.load(path)
                if meta.get('version') != VERSION:
                    raise ValueError('Latent-PPO requires Schema-3')
                return cls(old.hidden_dim, old.w, old.metadata)
            h, race = config.get('hidden_dim'), config.get('race', 'protoss')
            if (meta.get('arch') != ARCH or meta.get('version') != VERSION
                    or meta.get('latent_schema_version') != 1 or race not in ('protoss', 'zerg')
                    or type(h) is not int or h < 4 or h % 4 or k > h
                    or type(config.get('use_base_history')) is not bool
                    or config.get('schema_version') != VERSION
                    or config.get('heads') != 4 or config.get('layers') != 2
                    or config.get('compute_dtype', 'float64') != 'float64'
                    or meta.get('feature_dims') != feature_dims(race)
                    or meta.get('feature_schema') != feature_schema(race=race)):
                raise ValueError('incompatible latent architecture or feature schema')
            shapes = dict(_weight_shapes(h, race))
            shapes.update({'actor_latent.weight': (k, h), 'critic_latent.weight': (k, h)})
            if set(d.files) != set(shapes) | {'metadata'}:
                raise ValueError('incompatible latent weight keys')
            weights = {}
            for name, shape in shapes.items():
                value = d[name]
                if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError('invalid latent weight ' + name)
                weights[name] = value
        return cls(h, weights, meta)

    def __init__(self, hidden_dim, weights, metadata):
        super().__init__(hidden_dim, weights, metadata)
        self.num_latents = metadata['config'].get('num_latents', 0)
        self.calc_weights = ({k: v.astype(np.float64) for k, v in weights.items()}
                             if self.num_latents else weights)
        if self.num_latents:
            self.scale = np.float64(math.sqrt(hidden_dim))

    def _linear(self, name, x, bias=True):
        if not self.num_latents:
            return super()._linear(name, x, bias)
        out = x @ self.calc_weights[name+'.weight'].T
        if bias:
            out += self.calc_weights[name+'.bias']
        return out

    def _attention(self, name, query, tokens, edges, live, visible):
        if not self.num_latents:
            return super()._attention(name, query, tokens, edges, live, visible)
        pair = live[..., :, None] & visible[..., None, :]
        edge = _mask(edges, pair)
        part = self.hidden_dim//4
        def heads(x):
            return x.reshape(*x.shape[:-1],4,part)
        q,k,v = (heads(self._linear(name+'.'+n,x,False))
                 for n,x in (('query',query),('key',tokens),('value',tokens)))
        scores = np.einsum('...ihd,...jhd->...hij',q,k) / np.float64(math.sqrt(part))
        scores += np.moveaxis(self._linear(name+'.edge_bias',edge,False),-1,-3)
        mask = pair[...,None,:,:]
        scores = np.where(mask,scores,np.float64(-1e9))
        positive = np.exp(scores-scores.max(-1,keepdims=True))
        weights = np.where(mask,positive/positive.sum(-1,keepdims=True),np.float64(0.))
        ev = heads(self._linear(name+'.edge_value',edge,False))
        mixed = (np.einsum('...hij,...jhd->...ihd',weights,v) +
                 np.einsum('...hij,...ijhd->...ihd',weights,ev))
        mixed = mixed.reshape(*mixed.shape[:-2],self.hidden_dim)
        return _mask(self._linear(name+'.output',mixed,False),live)

    def _gru(self, name, x, prior):
        if not self.num_latents:
            return super()._gru(name, x, prior)
        iw = x @ self.calc_weights[name+'.weight_ih'].T+self.calc_weights[name+'.bias_ih']
        hw = prior @ self.calc_weights[name+'.weight_hh'].T+self.calc_weights[name+'.bias_hh']
        ir,iz,inn = np.split(iw,3,-1)
        hr,hz,hn = np.split(hw,3,-1)
        r = 1./(1.+np.exp(-np.clip(ir+hr,-80.,80.)))
        z = 1./(1.+np.exp(-np.clip(iz+hz,-80.,80.)))
        proposal = np.tanh(inn+r*hn)
        return (1.-z)*proposal+z*prior

    def _encoder(self, name, unit, foes, live, visible, batch, history):
        nodes, enemy = super()._encoder(name, unit, foes, live, visible, batch, history)
        if self.num_latents:
            z = np.asarray(batch['latent_z'])
            z = np.where(np.asarray(batch['valid'], bool), z, 0)
            prefix = 'actor' if name == 'actor_encoder' else 'critic'
            nodes = _mask(nodes + self.calc_weights[prefix + '_latent.weight'][z][..., None, :], live)
        return nodes, enemy

    def forward(self, batch, hidden=None, critic_hidden=None):
        if self.num_latents:
            if 'latent_z' not in batch:
                raise ValueError('K>0 policy requires latent_z [B,T]')
            z, valid = np.asarray(batch['latent_z']), np.asarray(batch['valid'], bool)
            if z.shape != valid.shape or z.dtype.kind not in 'iu':
                raise ValueError('latent_z must be an integer [B,T] array')
            if np.any(valid & ((z < 0) | (z >= self.num_latents))):
                raise ValueError('latent_z out of range on a valid step')
        if not self.num_latents:
            return super().forward(batch, hidden, critic_hidden)
        valid = np.asarray(batch['valid'],bool)
        live = np.asarray(batch['alive'],bool)&valid[...,None]
        visible = np.asarray(batch['enemy_mask'],bool)&valid[...,None]
        reset = np.asarray(batch['reset'],bool)
        roles = np.where(live,np.asarray(batch['roles'],np.int64),0)
        if np.any((roles<0)|(roles>3)):
            raise ValueError('live roles must be 0..3')
        B,T,N = live.shape
        H = self.hidden_dim
        if T==0 or N!=5:
            raise ValueError('expected nonempty [B,T,5] episode batch')
        hidden = np.zeros((B,N,H),np.float64) if hidden is None else np.asarray(hidden,np.float64)
        critic_hidden = np.zeros((B,H),np.float64) if critic_hidden is None else np.asarray(critic_hidden,np.float64)
        if hidden.shape!=(B,N,H) or critic_hidden.shape!=(B,H):
            raise ValueError('expected actor hidden [B,5,H] and critic hidden [B,H]')
        g = np.broadcast_to(np.asarray(batch['global'],np.float64)[...,None,:],(B,T,N,GLOBAL_DIM))
        summary = np.asarray(batch['summary'],np.float64)
        if not self.use_base_history:
            summary = summary.copy()
            summary[...,BASE_COLUMNS] = 0.
        protected = np.asarray(batch.get('protected_mask',np.zeros_like(live)),np.float64)
        bound = np.asarray(batch.get('enemy_roles',np.zeros_like(visible)),np.float64)
        unit = _mask(np.concatenate((np.asarray(batch['allies'],np.float64),summary,g,
                     np.eye(4,dtype=np.float64)[roles],protected[...,None],np.asarray(batch['self_geometry'],np.float64)),-1),live)
        foes = _mask(np.concatenate((np.asarray(batch['enemies'],np.float64),bound[...,None]),-1),visible)
        history = live&~reset&(np.asarray(batch['summary'])[...,0]>.5)
        actor,enemy = self._encoder('actor_encoder',unit,foes,live,visible,batch,history)
        critic,foe = self._encoder('critic_encoder',unit,foes,live,visible,batch,history)
        state = np.tanh(self._linear('critic_readout',np.concatenate((_mean(critic,live),_mean(foe,visible)),-1)))
        sequence = np.empty((B,T,N,H),np.float64)
        critic_sequence = np.empty((B,T,H),np.float64)
        episode_reset = (reset|~live).all(-1)
        for t in range(T):
            prior = _mask(hidden,live[:,t]&~reset[:,t])
            new = _mask(self._gru('memory',actor[:,t],prior),live[:,t])
            hidden = np.where(valid[:,t,None,None],new,hidden)
            sequence[:,t] = new
            prior_value = np.where(episode_reset[:,t,None],np.float64(0.),critic_hidden)
            v = self._gru('critic_memory',state[:,t],prior_value)
            critic_hidden = np.where(valid[:,t,None],v,critic_hidden)
            critic_sequence[:,t] = np.where(valid[:,t,None],v,np.float64(0.))
        attacks = self._linear('attack_query',sequence) @ self._linear('attack_key',enemy).swapaxes(-1,-2)/self.scale
        edges = _mask(np.asarray(batch['enemy_edges'],np.float64),live[..., :,None]&visible[...,None,:])
        attacks += self._linear('attack_edge',edges,False)[...,0]
        logits = np.concatenate((self._linear('basic_action',sequence),attacks),-1)
        legal = np.array(batch['legal'],bool,copy=True)
        legal[...,6:] &= visible[...,None,:]
        logits = np.where(legal&live[...,None],logits,np.float64(-1e9))
        logits[...,0] = np.where(live,logits[...,0],np.float64(0.))
        pair = np.concatenate((_mean(sequence,live),_mean(sequence,live&(roles==1)),_mean(sequence,live&(roles==2))),-1)
        term = self._linear('termination',pair)[...,0]
        value = self._linear('value',critic_sequence)[...,0]
        return dict(logits=logits,values=np.where(valid,value,np.float64(0.)),hidden=sequence,
                    final_hidden=hidden,critic_hidden=critic_sequence,final_critic_hidden=critic_hidden,
                    termination_logits=np.where(valid,term,np.float64(0.)))

    def step(self, batch, hidden=None, critic_hidden=None):
        keys = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive', 'enemy_mask',
                'reset', 'valid', 'roles', 'self_geometry', 'ally_edges', 'enemy_edges')
        optional = ('prev_base_action', 'prev_exec_action', 'enemy_roles', 'protected_mask', 'latent_z')
        keys += tuple(k for k in optional if k in batch)
        result = self.forward({k: np.expand_dims(batch[k], 1) for k in keys}, hidden, critic_hidden)
        frame = {k: (x if k.startswith('final_') else x[:, 0]) for k, x in result.items()}
        frame['hidden'] = result['final_hidden']
        return frame


NumpyPolicy = NumpyLatentPolicy
