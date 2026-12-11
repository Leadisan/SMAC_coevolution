"""Use the fitted continuation actor inside counterfactual planning only."""
from pathlib import Path
from ctypes import CDLL,c_int,c_double,POINTER
import importlib.util
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('next_legal_contact',H/'contact_policy.py');parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
class TeamPolicy(parent.TeamPolicy):
    def __init__(self,variant):
        super().__init__('glm_contact4')
        self.option.mode={'imitate_one':42,'imitate_full':43,'imitate_confident':44,'imitate_ensemble':45}[variant]
        self.option.lib=CDLL(str(H/'successor_physics.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.option.lib.set_observed_recovery.argtypes=[POINTER(c_int)]
