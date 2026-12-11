"""Simulate paired commands and two-tick pursuit before changing the incumbent's order."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from ctypes import CDLL, POINTER, c_double, c_int
from sys import path
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'skills/policy.py'
spec=spec_from_file_location('pair_phase_source',SRC); source=module_from_spec(spec);spec.loader.exec_module(source)

class TeamPolicy:
    def __init__(self,variant):
        self.base=source.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.option=source.Option('forward_model')
        self.option.lib=CDLL(str(HERE/'pair_model.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.variant=variant
        self.mode={'pair_commit':0,'pair_robust':1,'pair_brief':2}[variant]
        self.telemetry={}
    def act(self,payload,base_actions):
        old=self.base.act(payload,base_actions)
        # The Option wrapper reserves mode 1 for endgames, so pass an equivalent mode
        # number without that wrapper filter. The compiled selector receives the mapped code.
        self.option.mode={0:10,1:11,2:12}[self.mode]
        out=self.option.act(payload['state'],old)
        self.telemetry=self.option.telemetry
        return out
