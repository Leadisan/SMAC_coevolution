"""Alternative horizons and one- or two-actor edits per SMAC game decision."""
import importlib.util
from pathlib import Path
from ctypes import CDLL, POINTER, c_double, c_int
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('protoss_base_forecast',HERE/'policy.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
class TeamPolicy(original.TeamPolicy):
    def __init__(self,variant):
        super().__init__('forward_model')
        self.option.mode={'long_group':3,'sure_step':4,'paired_cast':5}[variant]
        self.option.lib=CDLL(str(HERE/'combat_grid.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),
                                                 POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
