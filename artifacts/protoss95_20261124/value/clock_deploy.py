from pathlib import Path
from ctypes import CDLL,c_double,POINTER
from importlib.util import spec_from_file_location,module_from_spec
import json
HERE=Path(__file__).resolve().parent
spec=spec_from_file_location('fitted_geometry_clock',HERE.parent/'trials/clock/policy.py');clock=module_from_spec(spec);spec.loader.exec_module(clock)
class TeamPolicy:
    def __init__(self,variant):
        self.base=clock.TeamPolicy('shot_history_safe')
        self.lib=CDLL(str(HERE/'clock_value.so'));self.lib.select_protoss.argtypes=self.base.option.lib.select_protoss.argtypes;self.base.option.lib=self.lib
        self.lib.set_mix.argtypes=[POINTER(c_double),c_double]
        w=json.loads((HERE/'weights.json').read_text())['weights'];self.weights=(c_double*len(w))(*w)
        self.mix={'clock_geometry':.4,'clock_geometry_low':.2}[variant];self.telemetry={}
    def act(self,payload,base):
        self.lib.set_mix(self.weights,self.mix)
        result=self.base.act(payload,base);self.telemetry=self.base.telemetry.copy();self.telemetry['mix']=self.mix;return result
