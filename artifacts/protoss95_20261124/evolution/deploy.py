from ctypes import CDLL,POINTER,c_double
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent;H=HERE.parent
sp=spec_from_file_location('population_public_clock',H/'trials/clock/policy.py');clock=module_from_spec(sp);sp.loader.exec_module(clock)
class TeamPolicy:
    def __init__(self,variant):
        self.inc=clock.TeamPolicy('shot_history_safe');self.lib=CDLL(str(HERE/'search.so'))
        self.lib.select_protoss.argtypes=self.inc.option.lib.select_protoss.argtypes
        self.lib.set_weights.argtypes=[POINTER(c_double),POINTER(c_double)]
        self.inc.option.lib=self.lib
        w=json.loads((H/'value/weights.json').read_text())['weights']
        settings=json.loads((HERE/'members'/(variant+'.json')).read_text())['parameters']
        self.weights=(c_double*len(w))(*w);self.params=(c_double*len(settings))(*settings);self.telemetry={}
    def act(self,payload,base):
        self.lib.set_weights(self.weights,self.params)
        result=self.inc.act(payload,base);self.telemetry=self.inc.telemetry;return result
