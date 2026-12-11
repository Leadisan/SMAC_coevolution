"""Use forward-path geometry while retaining all movement-timing checks."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from direction_runtime import RouteMatch, RoutePolicy as Original, BASE_SHA, old
from contact_features import extract, NAMES
from direction_score import choose


class RoutePolicy(Original):
    def __init__(self, mode='parent', params=None):
        self.clearance_rule=mode=='clearance'
        super().__init__('strong' if params or self.clearance_rule else mode)
        if params:
            assert params['base_sha256']==BASE_SHA and params['kind']=='stalker_directions_only_contact'
            assert params['features']==list(NAMES)
        self.direction_params=params

    @classmethod
    def clearance(cls):
        return cls(mode='clearance')

    def act(self,obs,mask,rng,deterministic):
        ref,logp,h=old.RoutePolicy.act(self,obs,mask,rng,deterministic);z=self.last
        lower=self.inputs['lower'];gate=z['compete'] and 2<=ref<=5 and self.mode=='strong'
        a=ref;pred={}
        if gate and (self.direction_params or self.clearance_rule):
            payload,owner,target,prev=self.public_input
            features=extract(payload,owner,target,lower,self.inputs,prev)
            if self.clearance_rule:
                idx=NAMES.index('forward_ally_gap')
                clear=[direction for direction,values in features.items() if values[idx]>0]
                if features[ref][idx]<=0 and clear:
                    a=old.rule_choice({**self.inputs,'lower':clear},z['base_logits'],True)
                pred={str(i):{'forward_ally_gap':v[idx]*2.} for i,v in features.items()}
            else:
                a,pred=choose(self.direction_params,features,ref)
            assert a in lower and mask[a]
        assert (2<=a<=5)==(2<=ref<=5) and (gate or a==ref)
        z.update(movement_reference_action=ref,direction_gate=bool(gate),direction_allowed=list(lower) if gate else [],
                 direction_changed=bool(a!=ref),direction_scores=pred)
        return int(a),logp,h
