"""Guarded front-to-partner startup on vulnerable rosters, otherwise a supported Stalker shot."""
from teamwork import load,scattered
from public import *
class TeamPolicy:
    def __init__(self,variant):self.variant=variant;self.child=None
    def act(self,payload,base):
        if self.child is None:
            ag=list(public(payload['state']).values());team=[u['unit_type_id'] for u in ag]
            if scattered(team,team.count(74),[u['position'] for u in ag]):self.mode='ready_relay';self.child=load('guarded_relay').TeamPolicy(self.mode)
            elif self.variant=='adaptive_base':self.mode='expanded_switch';self.child=expanded_switch.TeamPolicy(self.mode)
            elif self.variant=='adaptive_pair':self.mode='pair_release';self.child=load('fire_choices').TeamPolicy(self.mode)
            elif self.variant=='adaptive_duel':self.mode='duel_team';self.child=load('last_team').TeamPolicy(self.mode)
            elif self.variant=='adaptive_finish':self.mode='finish_idle';self.child=load('volley').TeamPolicy(self.mode)
            elif self.variant=='adaptive_learned':self.mode='learned_shot';self.child=load('learned_shot').TeamPolicy(self.mode)
            else:self.mode='rare_retap';self.child=load('shot_clock').TeamPolicy(self.mode)
        out=self.child.act(payload,base);self.telemetry={'chosen':self.mode,'detail':getattr(self.child,'telemetry',{})};return out
