"""Endgame races with one or two allies against one or two visible units."""
from ctypes import CDLL,POINTER,c_double,c_int
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
HERE=Path(__file__).resolve().parent
spec=spec_from_file_location('duel_source',HERE.parents[1]/'skills/policy.py');src=module_from_spec(spec);spec.loader.exec_module(src)
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant
        self.base=src.TeamPolicy('forward_model') if variant.endswith('forward') else src.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.option=src.Option('forward_model')
        self.option.mode=21 if 'long' in variant else 20
        self.option.lib=CDLL(str(HERE/'duel.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];base=self.base.act(payload,base_actions)
        # Keep the active pursuit estimate warm until a small fight appears.
        if sum(u['alive'] for u in s['allies'].values())>2 or len(s['visible_enemies'])>2:
            self.option.pursuit.update(s)
            return base
        out=self.option.act(s,base);self.telemetry=self.option.telemetry
        return out
