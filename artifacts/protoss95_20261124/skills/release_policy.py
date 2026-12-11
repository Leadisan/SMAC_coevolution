"""Forecast own weapon release probabilities from legal observations of the last two frames."""
import json
from pathlib import Path
from ctypes import CDLL,POINTER,c_int,c_double
import importlib.util
H=Path(__file__).resolve().parent
def module(name):
    sp=importlib.util.spec_from_file_location('release_'+name,H/(name+'.py'))
    result=importlib.util.module_from_spec(sp);sp.loader.exec_module(result);return result
parent=module('contact_policy');fire=module('fire_features');movement=module('movement_estimate')
class TeamPolicy(parent.TeamPolicy):
    def __init__(self,variant):
        super().__init__('glm_contact4');self.frame=None
        self.option.lib=CDLL(str(H/'release_physics.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.option.lib.set_observed_recovery.argtypes=[POINTER(c_int)]
        self.option.lib.set_release_predictions.argtypes=[POINTER(c_double)]
        self.option.mode=16 if variant=='release_zero' else 17
        self.tree=json.loads((H/'fire_tree.json').read_text())['tree']
    def act(self,payload,base):
        state=payload['state'];now=fire.prepare(state);pred=(c_double*55)(*[-1.]*55)
        for a in now['allies']:
            i=int(a[1:])
            for action in [1]+[6+int(e[1:]) for e,r in state['relations'][a].items() if r['smac_attack_available']]:
                f=fire.features(self.frame,now,a,action)
                if f:pred[11*i+action]=movement.predict(self.tree,f)[0]
        self.option.lib.set_release_predictions(pred)
        out=super().act(payload,base);now['actions']=out;self.frame=now
        self.telemetry['release_probabilities']={a:round(pred[11*int(a[1:])+out[int(a[1:])]],3) for a in now['allies'] if out[int(a[1:])]==1 or out[int(a[1:])]>=6}
        return out
