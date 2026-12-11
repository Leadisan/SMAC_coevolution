"""Compare entire G/neural plans before refinement; never label MPC actions as PPO draws."""
import json
from pathlib import Path
import numpy as np
from .fm_runtime import ForwardModel, legal_mask, validate_actions


def configuration(value=None):
    cfg=dict(hybrid_mode='search',length=64,moves=2,threshold=0.,nn_bias=0.,top2=False,beam=3,joint=1)
    if value:
        if isinstance(value,dict): other=value
        elif str(value).lstrip().startswith('{'): other=json.loads(value)
        elif Path(str(value)).is_file(): other=json.loads(Path(value).read_text())
        else:
            other={}
            for item in str(value).split(','):
                k,v=item.split('=',1)
                other[k]=v if k=='hybrid_mode' else v.lower() in ('on','true','1') if k=='top2' else float(v)
        if other.keys()-cfg.keys(): raise ValueError('unknown hybrid configuration keys')
        cfg.update(other)
    if cfg['hybrid_mode'] not in ('search','g_only','nn_only'): raise ValueError('invalid hybrid_mode')
    for k in ('length','moves','beam','joint'):
        if int(cfg[k])!=cfg[k]:raise ValueError('integer search parameter required')
        cfg[k]=int(cfg[k])
    if not np.isfinite([cfg['threshold'],cfg['nn_bias']]).all():raise ValueError('nonfinite hybrid parameter')
    return cfg


def top_two_joint(logits,legal):
    """The second most likely factorized joint plan differs at its cheapest runner-up."""
    logits=np.asarray(logits)
    if logits.shape!=(5,11) or not np.isfinite(logits).all():
        raise ValueError('finite 5x11 neural logits required')
    scores=np.where(legal,logits,-np.inf)
    first=scores.argmax(-1).astype(np.int32); second=first.copy(); choices=[]
    for i in range(5):
        options=np.flatnonzero(legal[i]); ordered=options[np.argsort(-scores[i,options],kind='stable')]
        if len(ordered)>1:choices.append((scores[i,ordered[0]]-scores[i,ordered[1]],i,ordered[1]))
    if choices:
        _,i,a=min(choices);second[i]=a
    return first,second


class HybridPolicy:
    def __init__(self,cfg=None,race='protoss'):
        self.cfg=configuration(cfg);self.race=race;self.fm=None
        if self.cfg['hybrid_mode']=='search':
            self.fm=ForwardModel(race,length=self.cfg['length'],passes=self.cfg['moves'],threshold=self.cfg['threshold'],beam=self.cfg['beam'],joint=self.cfg['joint'])
        self.telemetry={}
    def choose(self,state,base,logits):
        legal=legal_mask(state);base=validate_actions(base,legal);nn,other=top_two_joint(logits,legal)
        mode=self.cfg['hybrid_mode'];self.telemetry={'mode':mode,'g_proposal':base.tolist(),'nn_proposal':nn.tolist()}
        if mode=='g_only':return base.tolist()
        if mode=='nn_only' or not state['visible_enemies']:return nn.tolist()
        plans=[base,nn]+([other] if self.cfg['top2'] and not np.array_equal(other,nn) else [])
        acts,info=self.fm.choose(state,plans,[0.]+[self.cfg['nn_bias']]*(len(plans)-1))
        self.telemetry.update(info);return acts
