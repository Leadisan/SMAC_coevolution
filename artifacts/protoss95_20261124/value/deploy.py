"""Use a position value fit on natural development games to select among legal orders."""
from ctypes import CDLL,POINTER,c_double,c_int
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
spec=spec_from_file_location('native_value_policy',HERE.parent/'skills/policy.py')
model=module_from_spec(spec);spec.loader.exec_module(model)
class TeamPolicy:
    def __init__(self,variant):
        self.inc=model.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.option=model.Option('forward_model')
        self.lib=CDLL(str(HERE/'planner.so'));self.lib.select_protoss.argtypes=self.option.lib.select_protoss.argtypes
        self.lib.configure_value.argtypes=[POINTER(c_double),c_double,c_double];self.option.lib=self.lib
        self.variant=variant;weights=json.loads((HERE/'weights.json').read_text())['weights']
        self.weights=(c_double*len(weights))(*weights);self.telemetry={}
    def act(self,payload,base_actions):
        old=self.inc.act(payload,base_actions);s=payload['state']
        live=sum(u['alive'] for u in s['allies'].values())
        fraction={'geometry_blend':.4,'geometry_main':.8,'geometry_end':.75 if live<=3 else 0.}[self.variant]
        self.lib.configure_value(self.weights,90.,fraction)
        out=self.option.act(s,old);self.telemetry=self.option.telemetry
        self.telemetry['geometry_mix']=fraction
        return out
