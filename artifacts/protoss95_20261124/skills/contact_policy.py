"""Ablate GLM's contact-margin terminal feature with the same game predictor and search."""
from ctypes import CDLL, POINTER, c_double, c_int
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('contact_parent',HERE/'policy.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
class TeamPolicy(base.TeamPolicy):
    def __init__(self,variant):
        super().__init__('forward_model')
        self.option.mode={'glm_contact4':9,'learned_contact4':10,'contact_off7':11,'glm_contact7':12}[variant]
        self.option.lib=CDLL(str(HERE/'contact_physics.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.option.lib.set_observed_recovery.argtypes=[POINTER(c_int)]
        self.previous={}
    def act(self,payload,old):
        u=payload['state']['allies']
        shield={a:v['shield'] for a,v in u.items() if v['alive']}
        flags=(c_int*5)()
        for a,hp in shield.items():
            flags[int(a[1:])]=int(hp-self.previous.get(a,hp)>.05 and hp<u[a]['max_shield']-.05)
        self.option.lib.set_observed_recovery(flags)
        self.previous=shield
        return super().act(payload,old)
