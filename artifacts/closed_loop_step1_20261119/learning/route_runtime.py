"""Native SMAC route head on top of the frozen walker and immediate return."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE = ROOT/'artifacts/phase_return_20261118'
sys.path[:0] = [str(PHASE/'learning'), str(PHASE/'routes')]
from phase_runtime import BASE, BASE_POLICY, BASE_CHECKPOINT, BASE_SHA, ORIGINAL, PhaseMatch, PhasePolicy, bind
from policy import load_json, sha
from route_metric import prior, route_decision


class RoutePolicy(PhasePolicy):
    def __init__(self, parameters=None, mode='parent'):
        super().__init__()
        self.mode = mode
        if mode=='learned':
            assert parameters['base_sha256']==BASE_SHA and parameters['kind']=='stalker_route_residual'
            self.weight = np.asarray(parameters['weight'],np.float32)
            self.bias = np.asarray(parameters['bias'],np.float32)
            assert self.weight.shape==(12,36) and self.bias.shape==(12,) and np.isfinite(self.weight).all() and np.isfinite(self.bias).all()
        else:
            assert mode in ('parent','heuristic') and parameters is None

    @classmethod
    def load(cls,path):
        return cls(load_json(path),'learned')

    @classmethod
    def heuristic(cls):
        return cls(mode='heuristic')

    def act(self,obs,mask,rng,deterministic):
        frozen, frozen_logp, hidden_before = super().act(obs,mask,rng,True)
        state = self.last
        immediate = state['eligible']
        reference_action = state['bound'] if immediate else frozen
        lower = self.route_inputs['lower_moves']
        eligible = self.cd>8 and not self.prior_accepted_move and bool(lower)
        if eligible:
            assert not immediate and all(mask[i] and 2<=i<=5 for i in lower)
        route_flags=np.asarray([i in lower for i in range(2,6)],np.float32)
        feats=np.concatenate((state['hidden'],route_flags))
        action=reference_action
        logp=0. if immediate else frozen_logp
        if eligible and self.mode=='heuristic':
            projected=self.route_inputs['projected_exposure']
            action=min(lower,key=lambda i:(projected[i],-state['base_logits'][i],i))
            logp=0.
        if eligible and self.mode=='learned':
            residual=self.weight@feats+self.bias
            logits=state['base_logits']+residual[:11]
            logits[lower]+=residual[11]
            masked=np.where(mask,logits,-1e9)
            probs=np.exp((masked-masked.max()).astype(np.float64))
            probs/=probs.sum()
            action=int(np.argmax(masked)) if deterministic else int(rng.choice(11,p=probs))
            logp=float(np.log(probs[action]))
        state.update(used=immediate, route_eligible=eligible, route_used=eligible and self.mode!='parent',
                     reference_action=reference_action, route_features=feats,lower_moves=lower)
        if immediate:
            state['final_bound_probability']=1.
        return action, logp, hidden_before


class RouteMatch(PhaseMatch):
    def step(self,deterministic=True):
        before=self.payload
        assignment=self.option[:2] if self.option is not None else bind(before,self.plan)
        lower = []
        if assignment is not None and self.policy is not None:
            owner=assignment[0]
            actor=f'u{owner}'
            cd=before['state']['allies'][actor]['weapon_cooldown_loops']
            if cd>8:
                _,_,projected,lower,_=prior.opportunities(before,actor)
            else:
                projected={}
            self.policy.route_inputs=dict(lower_moves=lower,projected_exposure=projected)
        row,token=super().step(deterministic)
        row.update(route=route_decision(before,self.payload,row),route_eligible=False,route_used=False,
                   route_phase_pre_move=False,return_eligible=False,route_lower_moves=[])
        if row['owner'] is not None and self.policy is not None:
            state=self.policy.last
            row.update(route_eligible=state['route_eligible'],route_used=state['route_used'],
                       owner_reference_action=state['reference_action'],return_eligible=state['eligible'],
                       route_phase_pre_move=not row['phase_prior_accepted_move'],route_lower_moves=lower)
            if row['route']:
                assert row['route']['lower_moves']==lower
            assert not(row['route_eligible'] and row['return_eligible'])
            if not row['route_used']:
                assert row['owner_action']==row['owner_reference_action']
            if token is not None:
                token.update(route_features=state['route_features'].tolist(),route_eligible=row['route_eligible'],
                             lower_mask=[a in lower for a in range(11)])
        return row,token
