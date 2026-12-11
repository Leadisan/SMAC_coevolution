"""Assign persistent focus, kiting, threat-priority or spacing behaviours in a public forward model."""
from ctypes import CDLL,POINTER,c_double,c_int
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
HERE=Path(__file__).resolve().parent;H=HERE.parent
spec=spec_from_file_location('script_portfolio_clock',H/'trials/clock/policy.py');clock=module_from_spec(spec);spec.loader.exec_module(clock)
class TeamPolicy:
    def __init__(self,variant):
        self.inc=clock.TeamPolicy('shot_history_safe');self.variant=variant;self.telemetry={}
        self.lib=CDLL(str(HERE/'portfolio.so'));self.lib.select_scripts.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_int),POINTER(c_double)]
    def act(self,payload,base):
        s=payload['state'];old=self.inc.act(payload,base);us={k:v for k,v in s['allies'].items() if v['alive']};vs=s['visible_enemies'];self.telemetry={}
        if not us or not vs:return old
        if self.variant=='scripts_late' and len(us)>3:return old
        if min(row['distance'] for a in us for row in s['relations'][a].values())>10:return old
        raw=(c_double*70)();mask=(c_int*55)();ff=(c_int*5)(*[-1]*5);out=(c_int*5)();roles=(c_int*5)();delta=c_double()
        for side,units in ((0,us),(5,vs)):
            for k,u in units.items():
                i=int(k[1:]);j=7*(side+i)
                cd=self.inc.option.estimator.cooldowns.get(k,0) if side else u['weapon_cooldown_loops']
                raw[j:j+7]=[*u['position'],u['health'],u['shield'],cd,clock.KINDS[u['unit_type_id']],u['radius']]
                if side:ff[i]=int(self.inc.option.pursuit.follow[k][1:]);continue
                mask[11*i+1]=1
                for m in s['movement_candidates'][k]:mask[11*i+int(m)]=1
                for e,r in s['relations'][k].items():
                    if r['smac_attack_available']:mask[11*i+6+int(e[1:])]=1
        mode={'scripts_12':0,'scripts_team':1,'scripts_late':0,'scripts_8':2}[self.variant]
        self.lib.select_scripts(raw,mask,(c_int*5)(*old),ff,mode,out,roles,delta)
        assert all(out[i]==old[i] or mask[11*i+out[i]] for i in range(5))
        self.telemetry={'scripts':list(roles),'estimated_gain':round(delta.value,2),'changed':[i for i in range(5) if old[i]!=out[i]]}
        return list(out)
