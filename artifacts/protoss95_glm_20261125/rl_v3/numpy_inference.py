"""Torch-free schema 3 inference with explicit legacy schema 1/2 dispatch."""
import json
import math
import numpy as np

if __package__:
    from . import features, legacy_numpy
else:
    import features, legacy_numpy

ALLY_DIM, ENEMY_DIM = features.ALLY_DIM, features.ENEMY_DIM
SUMMARY_DIM, GLOBAL_DIM = features.SUMMARY_DIM, features.GLOBAL_DIM
BASE_COLUMNS = legacy_numpy.BASE_COLUMNS
binding_widths = legacy_numpy.binding_widths
ARCH = 'edge_entity_pointer_dual_gru_public_critic'
VERSION = 3
SELF_DIM, ALLY_EDGE_DIM, ENEMY_EDGE_DIM = 13, 5, 8


def feature_dims(race='protoss'):
    return dict(allies=ALLY_DIM, enemies=ENEMY_DIM, summary=SUMMARY_DIM, context=GLOBAL_DIM,
                self_geometry=16 if race=='zerg' else SELF_DIM, ally_edges=ALLY_EDGE_DIM, enemy_edges=11 if race=='zerg' else ENEMY_EDGE_DIM)


def feature_schema(version=VERSION, race='protoss'):
    if version in (1, 2):
        return legacy_numpy.feature_schema(version)
    schema = legacy_numpy.feature_schema(2)
    schema.update(self_geometry=list(features.SELF_GEOMETRY_FIELDS),
                  ally_edges=list(features.ALLY_EDGE_FIELDS), enemy_edges=list(features.ENEMY_EDGE_FIELDS))
    if race=='zerg':
        schema['allies'][:3]=['zergling','hydralisk','baneling']
        schema['enemies'][:3]=['zergling','hydralisk','baneling']
        schema['self_geometry']+=['own_baneling','nearest_enemy_blast_margin','hydra_native_ring']
        schema['enemy_edges']+=['enemy_baneling','blast_margin','hydra_native_ring']
    return schema


def _weight_shapes(h, race='protoss'):
    shapes = {}
    def linear(name, out, inp, bias=True):
        shapes[name+'.weight'] = (out, inp)
        if bias:
            shapes[name+'.bias'] = (out,)
    for prefix in ('actor_encoder.', 'critic_encoder.'):
        linear(prefix+'friendly', h, ALLY_DIM+SUMMARY_DIM+GLOBAL_DIM+5+(16 if race=='zerg' else SELF_DIM))
        linear(prefix+'enemy', h, ENEMY_DIM+1)
        linear(prefix+'previous_targets', h, 2*h, False)
        for layer in range(2):
            p = prefix+f'layers.{layer}.'
            linear(p+'mix', h, 3*h)
            for name, edge_dim in (('team_attn.', ALLY_EDGE_DIM), ('enemy_attn.', 11 if race=='zerg' else ENEMY_EDGE_DIM)):
                for proj in ('query', 'key', 'value', 'output'):
                    linear(p+name+proj,h,h,False)
                linear(p+name+'edge_bias',4,edge_dim,False)
                linear(p+name+'edge_value',h,edge_dim,False)
    for name in ('memory.', 'critic_memory.'):
        for side in ('ih', 'hh'):
            shapes[name+'weight_'+side] = (3*h,h)
            shapes[name+'bias_'+side] = (3*h,)
    linear('basic_action',6,h)
    linear('attack_query',h,h)
    linear('attack_key',h,h)
    linear('attack_edge',1,11 if race=='zerg' else ENEMY_EDGE_DIM,False)
    linear('termination',1,3*h)
    linear('critic_readout',h,2*h)
    linear('value',1,h)
    return shapes


_mask, _mean = legacy_numpy._mask, legacy_numpy._mean


class NumpyPolicy:
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(d['metadata'].item())
            if meta.get('version') in (1,2):
                return legacy_numpy.NumpyPolicy.load(path)
            config = meta.get('config', {})
            race = config.get('race','protoss')
            if race not in ('protoss','zerg'):raise ValueError('unsupported race')
            if (meta.get('arch') != ARCH or meta.get('version') != VERSION
                    or meta.get('feature_dims') != feature_dims(race) or meta.get('feature_schema') != feature_schema(race=race)
                    or config.get('schema_version') != VERSION or config.get('heads') != 4 or config.get('layers') != 2):
                raise ValueError('incompatible rl_v3 model architecture or feature schema')
            h = config.get('hidden_dim')
            if type(h) is not int or h < 4 or h % 4 or type(config.get('use_base_history')) is not bool:
                raise ValueError('invalid schema 3 configuration')
            shapes = _weight_shapes(h,race)
            if set(d.files) != set(shapes) | {'metadata'}:
                raise ValueError('incompatible schema 3 weight keys')
            weights = {}
            for name, shape in shapes.items():
                x = d[name]
                if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError('invalid model weight '+name)
                weights[name] = x
        return cls(h,weights,meta)

    def __init__(self, hidden_dim, weights, metadata):
        self.hidden_dim,self.w,self.metadata = hidden_dim,weights,metadata
        self.use_base_history = metadata['config']['use_base_history']
        self.scale = np.float32(math.sqrt(hidden_dim))

    def _linear(self, name, x, bias=True):
        out = x @ self.w[name+'.weight'].T
        if bias:
            out += self.w[name+'.bias']
        return out

    def _attention(self, name, query, tokens, edges, live, visible):
        pair = live[..., :, None] & visible[..., None, :]
        edge = _mask(edges, pair)
        part = self.hidden_dim//4
        def heads(x):
            return x.reshape(*x.shape[:-1],4,part)
        q,k,v = (heads(self._linear(name+'.'+n,x,False))
                 for n,x in (('query',query),('key',tokens),('value',tokens)))
        scores = np.einsum('...ihd,...jhd->...hij',q,k) / np.float32(math.sqrt(part))
        scores += np.moveaxis(self._linear(name+'.edge_bias',edge,False),-1,-3)
        mask = pair[...,None,:,:]
        scores = np.where(mask,scores,np.float32(-1e9))
        positive = np.exp(scores-scores.max(-1,keepdims=True))
        weights = np.where(mask,positive/positive.sum(-1,keepdims=True),np.float32(0.))
        ev = heads(self._linear(name+'.edge_value',edge,False))
        mixed = (np.einsum('...hij,...jhd->...ihd',weights,v) +
                 np.einsum('...hij,...ijhd->...ihd',weights,ev))
        mixed = mixed.reshape(*mixed.shape[:-2],self.hidden_dim)
        return _mask(self._linear(name+'.output',mixed,False),live)

    def _encoder(self, name, unit, foes, live, visible, batch, history):
        enemy = _mask(np.tanh(self._linear(name+'.enemy',foes)),visible)
        targets = []
        for key in ('prev_base_action','prev_exec_action'):
            if key not in batch or (key=='prev_base_action' and not self.use_base_history):
                targets.append(np.zeros_like(enemy))
                continue
            index = np.asarray(batch[key],np.int64)-6
            in_range = (index>=0)&(index<5)
            index = np.clip(index,0,4)
            known = history & in_range & np.take_along_axis(visible,index,-1)
            chosen = np.take_along_axis(enemy,index[...,None],axis=-2)
            targets.append(_mask(chosen,known))
        prior = self._linear(name+'.previous_targets',np.concatenate(targets,-1),False)
        allies = _mask(np.tanh(self._linear(name+'.friendly',unit)+prior),live)
        for layer in range(2):
            p = name+f'.layers.{layer}'
            team = self._attention(p+'.team_attn',allies,allies,np.asarray(batch['ally_edges'],np.float32),live,live)
            opponents = self._attention(p+'.enemy_attn',allies,enemy,np.asarray(batch['enemy_edges'],np.float32),live,visible)
            allies = _mask(np.tanh(allies+self._linear(p+'.mix',np.concatenate((allies,team,opponents),-1))),live)
        return allies,enemy

    def _gru(self, name, x, prior):
        iw = x @ self.w[name+'.weight_ih'].T+self.w[name+'.bias_ih']
        hw = prior @ self.w[name+'.weight_hh'].T+self.w[name+'.bias_hh']
        ir,iz,inn = np.split(iw,3,-1)
        hr,hz,hn = np.split(hw,3,-1)
        r = 1./(1.+np.exp(-np.clip(ir+hr,-80.,80.)))
        z = 1./(1.+np.exp(-np.clip(iz+hz,-80.,80.)))
        proposal = np.tanh(inn+r*hn)
        return (1.-z)*proposal+z*prior

    def forward(self, batch, hidden=None, critic_hidden=None):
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
        hidden = np.zeros((B,N,H),np.float32) if hidden is None else np.asarray(hidden,np.float32)
        critic_hidden = np.zeros((B,H),np.float32) if critic_hidden is None else np.asarray(critic_hidden,np.float32)
        if hidden.shape!=(B,N,H) or critic_hidden.shape!=(B,H):
            raise ValueError('expected actor hidden [B,5,H] and critic hidden [B,H]')
        g = np.broadcast_to(np.asarray(batch['global'],np.float32)[...,None,:],(B,T,N,GLOBAL_DIM))
        summary = np.asarray(batch['summary'],np.float32)
        if not self.use_base_history:
            summary = summary.copy()
            summary[...,BASE_COLUMNS] = 0.
        protected = np.asarray(batch.get('protected_mask',np.zeros_like(live)),np.float32)
        bound = np.asarray(batch.get('enemy_roles',np.zeros_like(visible)),np.float32)
        unit = _mask(np.concatenate((np.asarray(batch['allies'],np.float32),summary,g,
                     np.eye(4,dtype=np.float32)[roles],protected[...,None],np.asarray(batch['self_geometry'],np.float32)),-1),live)
        foes = _mask(np.concatenate((np.asarray(batch['enemies'],np.float32),bound[...,None]),-1),visible)
        history = live&~reset&(np.asarray(batch['summary'])[...,0]>.5)
        actor,enemy = self._encoder('actor_encoder',unit,foes,live,visible,batch,history)
        critic,foe = self._encoder('critic_encoder',unit,foes,live,visible,batch,history)
        state = np.tanh(self._linear('critic_readout',np.concatenate((_mean(critic,live),_mean(foe,visible)),-1)))
        sequence = np.empty((B,T,N,H),np.float32)
        critic_sequence = np.empty((B,T,H),np.float32)
        episode_reset = (reset|~live).all(-1)
        for t in range(T):
            prior = _mask(hidden,live[:,t]&~reset[:,t])
            new = _mask(self._gru('memory',actor[:,t],prior),live[:,t])
            hidden = np.where(valid[:,t,None,None],new,hidden)
            sequence[:,t] = new
            prior_value = np.where(episode_reset[:,t,None],np.float32(0.),critic_hidden)
            v = self._gru('critic_memory',state[:,t],prior_value)
            critic_hidden = np.where(valid[:,t,None],v,critic_hidden)
            critic_sequence[:,t] = np.where(valid[:,t,None],v,np.float32(0.))
        attacks = self._linear('attack_query',sequence) @ self._linear('attack_key',enemy).swapaxes(-1,-2)/self.scale
        edges = _mask(np.asarray(batch['enemy_edges'],np.float32),live[..., :,None]&visible[...,None,:])
        attacks += self._linear('attack_edge',edges,False)[...,0]
        logits = np.concatenate((self._linear('basic_action',sequence),attacks),-1)
        legal = np.array(batch['legal'],bool,copy=True)
        legal[...,6:] &= visible[...,None,:]
        logits = np.where(legal&live[...,None],logits,np.float32(-1e9))
        logits[...,0] = np.where(live,logits[...,0],np.float32(0.))
        pair = np.concatenate((_mean(sequence,live),_mean(sequence,live&(roles==1)),_mean(sequence,live&(roles==2))),-1)
        term = self._linear('termination',pair)[...,0]
        value = self._linear('value',critic_sequence)[...,0]
        return dict(logits=logits,values=np.where(valid,value,np.float32(0.)),hidden=sequence,
                    final_hidden=hidden,critic_hidden=critic_sequence,final_critic_hidden=critic_hidden,
                    termination_logits=np.where(valid,term,np.float32(0.)))

    def step(self, batch, hidden=None, critic_hidden=None):
        keys = ('allies','enemies','summary','global','legal','alive','enemy_mask','reset','valid','roles',
                'self_geometry','ally_edges','enemy_edges')
        keys += tuple(k for k in ('prev_base_action','prev_exec_action','enemy_roles','protected_mask') if k in batch)
        result = self.forward({k:np.expand_dims(batch[k],1) for k in keys},hidden,critic_hidden)
        frame = {k:(x if k.startswith('final_') else x[:,0]) for k,x in result.items()}
        frame['hidden'] = result['final_hidden']
        return frame
