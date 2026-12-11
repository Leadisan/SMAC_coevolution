"""For a dispersed ranged team route the bound front through its helper, otherwise release a firing window."""
from public import *
import importlib.util
def load(name):
    spec=importlib.util.spec_from_file_location('team_composition_'+name,HERE/(name+'.py'))
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj
def scattered(team,ranged,positions):
    return 4 not in team and ranged>=4 and max(math.dist(p,q) for p in positions for q in positions)>6
def arm_branch(variant,wide):
    if wide:return 'timed_hold' if variant.startswith('timed_') else 'relay_hold'
    return {'team_pair':'pair_release','team_rare':'rare_retap','team_protected':'protected_shot','team_learned':'learned_shot','timed_pair':'pair_release','timed_rare':'rare_retap'}[variant]
MODULE={'pair_release':'fire_choices','protected_shot':'fire_choices','rare_retap':'shot_clock','relay_hold':'relay','timed_hold':'cross_relay','learned_shot':'learned_shot'}
class TeamPolicy:
    def __init__(self,variant):self.variant=variant;self.child=None
    def act(self,payload,base):
        if self.child is None:
            allies=list(public(payload['state']).values());team=[u['unit_type_id'] for u in allies]
            branch=arm_branch(self.variant,scattered(team,team.count(74),[u['position'] for u in allies]))
            self.branch=branch;self.child=load(MODULE[branch]).TeamPolicy(branch)
        out=self.child.act(payload,base);self.telemetry={'branch':self.branch,'details':getattr(self.child,'telemetry',{})}
        return out
