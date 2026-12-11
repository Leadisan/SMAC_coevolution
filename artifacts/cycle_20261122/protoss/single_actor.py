"""Strict one-beat native causal ablation at the second decision of the isolated-target option."""
from public import *
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.actors={int(c) for c in variant.removeprefix('unit_')};self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.option=load('isolate_wave').TeamPolicy('wave_press');self.first=None
    def act(self,payload,base):
        old=self.base.act(payload,base);full=self.option.act(payload,base);step=to_row(payload)['step'];self.telemetry={}
        if self.first is None:
            if old==full:return old
            self.first=step
        if step!=self.first+1:return old
        out=old.copy()
        for i in self.actors:out[i]=full[i]
        self.telemetry={'actors':list(sorted(self.actors)),'original':old,'submitted':out};return out
