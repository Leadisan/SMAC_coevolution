"""Bind a later decision relative to the first divergence of the existing isolated-target skill."""
from public import *
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.option=load('isolate_wave').TeamPolicy('wave_press');self.variant=variant;self.start=None
    def act(self,payload,base):
        old=self.base.act(payload,base);full=self.option.act(payload,base);step=to_row(payload)['step'];self.telemetry={}
        if self.start is None:
            if full==old:return old
            self.start=step
        offset=step-self.start;mode=self.variant.removeprefix('offset_')
        if mode in ('moves','fires'):
            out=old.copy()
            if offset>0:
                for j,z in enumerate(full):
                    if (mode=='moves' and z in DELTA) or (mode=='fires' and z>=6):out[j]=z
        else:
            enabled=offset in [int(j) for j in mode]
            out=full if enabled else old
        self.telemetry={'relative_decision':offset,'base':old,'full':full,'submitted':out};return out
