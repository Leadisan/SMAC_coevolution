"""Native runtime for models using collision-corrected fire-coverage predictions."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from direction_runtime import BASE_SHA, RouteMatch, RoutePolicy as Reference, old
from reachable_pair import NAMES, choose, extract


class RoutePolicy(Reference):
    def __init__(self, mode='parent', params=None):
        super().__init__('strong' if params else mode)
        if params:
            assert params['kind']=='stalker_direction_reference_pair' and params['features']==list(NAMES)
            assert params['base_sha256']==BASE_SHA
        self.direction_params=params

    def act(self,obs,mask,rng,deterministic):
        reference,logp,h=old.RoutePolicy.act(self,obs,mask,rng,deterministic)
        z=self.last;lower=self.inputs['lower']
        gate=z['compete'] and 2<=reference<=5 and self.mode=='strong'
        a=reference;scores={}
        if gate and self.direction_params:
            p,owner,target,prev=self.public_input
            x=extract(p,owner,target,lower,self.inputs,prev)
            a,scores=choose(self.direction_params,x,reference)
            assert a in lower and mask[a]
        assert ((2<=a<=5)==(2<=reference<=5)) and (gate or a==reference)
        z.update(movement_reference_action=reference,direction_gate=bool(gate),direction_allowed=list(lower) if gate else [],
                 direction_changed=bool(a!=reference),direction_scores=scores)
        return int(a),logp,h
