"""Stack group-finishing for three or more units and legal single/two-ally re-engagement on the primary policy."""
from public import *
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=load('last_team').TeamPolicy('duel_team')
        self.base.base=load('protected_quorum').TeamPolicy('protected_quorum')
        self.volley=load('volley')
    def act(self,payload,base):
        raw=self.base.act(payload,base);meta={'small_team':self.base.telemetry}
        if self.variant=='duo_chain' and len(public(payload['state']))>=3:
            out,proposal=self.volley.plan(to_row(payload),raw,'finish_idle');meta['finisher']=proposal
        else:out=raw
        self.telemetry=meta;return out
