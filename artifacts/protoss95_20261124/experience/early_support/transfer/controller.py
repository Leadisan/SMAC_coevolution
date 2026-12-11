"""Execute the unchanged learned early-support decisions on the strong native base."""
from pathlib import Path
import sys
from importlib.util import spec_from_file_location,module_from_spec
HERE=Path(__file__).resolve().parent
S=HERE.parent;H=S.parents[1]
def load(k,p):
    sp=spec_from_file_location(k,p);m=module_from_spec(sp);sp.loader.exec_module(m);return m
option=load('early_support_original_tree',S/'recovery.py')
clock=load('reacquire_real_clock',H/'trials/clock/policy.py')
class TeamPolicy(option.TeamPolicy):
    def __init__(self,variant):
        super().__init__('learned')
        self.base=clock.TeamPolicy('shot_history_safe')
