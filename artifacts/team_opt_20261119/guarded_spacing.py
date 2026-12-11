"""Combine once-per-game front protection with same-target beam spacing."""
import importlib.util
from pathlib import Path

def load(stem):
    path=Path(__file__).with_name(stem+'.py')
    spec=importlib.util.spec_from_file_location('combo_'+stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

front=load('front_guard')
formation=load('formation')


class TeamPolicy:
    def __init__(self,variant):
        if variant!='guarded_spacing':raise ValueError(variant)
        self.guard=front.TeamPolicy('front_guard')
        self.space_enabled=None
        self.telemetry={}

    def act(self,payload,base_actions):
        # Exactly one call advances both the original split_muster and guard.
        after_guard=self.guard.act(payload,base_actions)
        g=self.guard.telemetry
        state=payload['state']
        if self.space_enabled is None:
            self.space_enabled=(g['controller']=='muster_contact' and
                any(u['alive'] and u['unit_type_id']==4 for u in state['allies'].values()))
        self.telemetry=dict(controller=g['controller'],guard=g.get('event'),guard_owner=g.get('owner'),
                            beam_changed=[],same_actor_competition=False)
        if not self.space_enabled:
            return after_guard
        owner=g.get('owner')
        original=after_guard.copy()
        if owner is not None:
            i=int(owner[1:]);original[i]=g['old']
        spaced=formation.spaced_orders(state,original)
        if owner is not None:
            i=int(owner[1:])
            self.telemetry['same_actor_competition']=(spaced[i]!=original[i] and spaced[i]!=after_guard[i])
            spaced[i]=after_guard[i]
        self.telemetry['beam_changed']=[k for k,(a,b) in enumerate(zip(after_guard,spaced)) if a!=b]
        return spaced
