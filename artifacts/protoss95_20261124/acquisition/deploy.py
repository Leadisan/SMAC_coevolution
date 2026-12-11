"""One public opening decision to influence whom a visible computer unit first follows."""
from pathlib import Path
from ctypes import CDLL,POINTER,c_double,c_int
from importlib.util import spec_from_file_location,module_from_spec
import math
HERE=Path(__file__).resolve().parent;H=HERE.parent
spec=spec_from_file_location('opening_clock',H/'trials/clock/policy.py');clock=module_from_spec(spec);spec.loader.exec_module(clock)
class TeamPolicy:
    def __init__(self,variant):
        self.inc=clock.TeamPolicy('shot_history_safe');self.variant=variant;self.turn=0;self.telemetry={}
        self.lib=CDLL(str(HERE/'opening.so'));self.lib.pick_open.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_int),POINTER(c_double)]
    def act(self,payload,base):
        s=payload['state'];old=self.inc.act(payload,base);self.turn+=1;self.telemetry={}
        if self.turn!=1:return old
        us={k:v for k,v in s['allies'].items() if v['alive']};vs=s['visible_enemies']
        if len(us)!=5 or not vs:return old
        def close(v):
            d=sorted(math.dist(v['position'],u['position']) for u in us.values());return d[1]-d[0]<=2.4
        if not any(close(v) for v in vs.values()):return old
        board=(c_double*70)();mask=(c_int*55)();locks=(c_int*5)();out=(c_int*5)();gain=c_double()
        for offset,units in ((0,us),(5,vs)):
            for k,v in units.items():
                i=int(k[1:]);j=(offset+i)*7
                board[j:j+7]=[*v['position'],v['health'],v['shield'],v['weapon_cooldown_loops'] if not offset else 0,clock.KINDS[v['unit_type_id']],v['radius']]
                if offset:continue
                mask[11*i+1]=1
                for a in s['movement_candidates'][k]:mask[11*i+int(a)]=1
        mode={'lock_sensitive':0,'lock_frozen':1,'lock_stable':2}[self.variant]
        self.lib.pick_open(board,mask,(c_int*5)(*old),mode,out,locks,gain)
        self.telemetry={'first_locks':{f'e{i}':f'u{a}' for i,a in enumerate(locks) if a>=0},'old':old,'changes':[i for i in range(5) if out[i]!=old[i]],'estimated_edge':round(gain.value,2)}
        return list(out)
