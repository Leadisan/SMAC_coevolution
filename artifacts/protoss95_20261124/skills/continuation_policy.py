"""Test whether a learned successor's actual command changes which first intervention is valuable."""
import importlib.util
from pathlib import Path
from ctypes import CDLL,POINTER,c_int,c_double
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('continuation_contact',H/'contact_policy.py')
parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
class TeamPolicy(parent.TeamPolicy):
    def __init__(self,variant):
        super().__init__('glm_contact4')
        self.option.lib=CDLL(str(H/'continuation_physics.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.option.lib.set_observed_recovery.argtypes=[POINTER(c_int)]
        self.option.mode={'resume_base':13,'resume_contact':14,'repeat_contact':15}[variant]
