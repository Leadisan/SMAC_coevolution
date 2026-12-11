"""After startup selection, join a shared target only if enough legal ready weapons can finish it."""
from public import *
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.volley=load('volley');self.variant=variant
    def act(self,payload,base):
        old=self.base.act(payload,base);out,plan=self.volley.plan(to_row(payload),old,'finish_bound' if self.variant=='finish_aimed' else 'finish_idle')
        self.telemetry={'upper':self.base.telemetry,'same_window_finisher':plan}
        return out
