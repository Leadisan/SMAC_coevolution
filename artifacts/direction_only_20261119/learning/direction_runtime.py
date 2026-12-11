"""Direction-only decision, sharing the frozen strong controller's movement time and options."""
from pathlib import Path
import importlib.util
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'artifacts/route_return_v2_20261119/learning/route_runtime.py'
spec=importlib.util.spec_from_file_location('frozen_route_v2_for_directions',OLD)
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
sys.path.insert(0,str(HERE))
from features import NAMES, extract, public_positions
from direction_score import choose
from phase_runtime import BASE_SHA, PhaseMatch, bind
from policy import load_json


class RoutePolicy(old.RoutePolicy):
    def __init__(self, mode='parent', params=None):
        self.direction_params=params
        super().__init__('strong' if params else mode)
        if params:
            assert params['base_sha256']==BASE_SHA and params['features']==list(NAMES)
            assert params['kind']=='stalker_directions_only_v1'

    @classmethod
    def load(cls,path):
        return cls(params=load_json(path))

    def act(self,obs,mask,rng,deterministic):
        reference,logp,h=super().act(obs,mask,rng,deterministic)
        z=self.last
        allowed=self.inputs['lower']
        gate=z['compete'] and 2<=reference<=5 and self.mode=='strong'
        action=reference
        predictions = {}
        if gate and self.direction_params:
            p,own,target,prev=self.public_input
            features=extract(p,own,target,allowed,self.inputs,prev)
            action,predictions=choose(self.direction_params,features,reference)
            assert action in allowed and bool(mask[action])
        assert (2<=action<=5)==(2<=reference<=5)
        assert gate or action==reference
        z.update(movement_reference_action=reference,direction_gate=bool(gate),direction_allowed=list(allowed) if gate else [],
                 direction_changed=bool(reference!=action),direction_scores=predictions)
        return int(action),logp,h


class RouteMatch(old.RouteMatch):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.previous_public=None

    def step(self,deterministic=True):
        before=self.payload
        bound=self.option[:2] if self.option is not None else bind(before,self.plan)
        if bound is not None and self.policy is not None:
            self.policy.public_input=(before,*bound,self.previous_public)
        row,token=super().step(deterministic)
        self.previous_public=public_positions(before)
        row.update(movement_reference_action=None, direction_gate=False,direction_allowed=[],direction_changed=False,direction_scores={})
        if row['owner'] is not None and self.policy is not None:
            for k in ('movement_reference_action','direction_gate','direction_allowed','direction_changed','direction_scores'):
                row[k]=self.policy.last[k]
            if self.policy.direction_params:
                ref=row['movement_reference_action']; act=row['owner_action']
                assert (2<=ref<=5)==(2<=act<=5)
                assert act in row['direction_allowed'] if row['direction_gate'] else ref==act
        return row,token
