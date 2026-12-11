"""Paired native action-ablation for the first multi-ally change on an isolated visible target."""
from public import *
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.option=load('isolate_wave').TeamPolicy('wave_press');self.variant=variant;self.first=False
    def act(self,payload,base):
        old=self.base.act(payload,base);full=self.option.act(payload,base);self.telemetry={}
        if self.first:return full if self.variant=='wave_omit_first' else old
        if old==full:return old
        self.first=True;out=old.copy()
        if self.variant=='wave_omit_first':return old
        for j,(x,y) in enumerate(zip(old,full)):
            if self.variant=='wave_one_joint' or self.variant=='wave_one_move' and y in DELTA or self.variant=='wave_one_fire' and y>=6:
                out[j]=y
        self.telemetry={'original':old,'joint':full,'submitted':out};return out
