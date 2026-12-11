"""Estimate several public multi-beat escort/focus contracts and bind the selected one."""
from pathlib import Path
import importlib.util,math
from ctypes import c_int,c_double,CDLL,POINTER
H=Path(__file__).resolve().parent
def mod(name):
    spec=importlib.util.spec_from_file_location('escort_'+name,H/(name+'.py'));res=importlib.util.module_from_spec(spec);spec.loader.exec_module(res);return res
contact=mod('contact_policy')
class TeamPolicy:
    def __init__(self,variant):
        self.reference=contact.TeamPolicy('glm_contact4');self.lib=CDLL(str(H/'escort_physics.so'))
        self.lib.select_escort.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double),POINTER(c_int)]
        self.locks=(c_int*3)(-1,-1,0);self.variant={'escort_trio':20,'escort_all':21,'escort_pair':22}[variant]
        self.telemetry={}
    def act(self,payload,base):
        cmd=self.reference.act(payload,base);s=payload['state'];live={a:u for a,u in s['allies'].items() if u['alive']};vs=s['visible_enemies'];self.telemetry={}
        if len(live)<2 or not vs:return cmd
        if min(r['distance'] for a in live for r in s['relations'][a].values())>11.:return cmd
        board=(c_double*70)();mask=(c_int*55)();follow=(c_int*5)(*[-1]*5);out=(c_int*5)();gain=c_double()
        for side,units in ((0,live),(5,vs)):
            for k,u in units.items():
                i=int(k[1:]);j=(i+side)*7
                board[j:j+7]=[*u['position'],u['health'],u['shield'],u['weapon_cooldown_loops'] if side==0 else 0.,{73:1,74:2,4:3}[u['unit_type_id']],u['radius']]
                if side:follow[i]=int(self.reference.option.pursuit.follow[k][1:])
                else:
                    mask[11*i+1]=1
                    for a in s['movement_candidates'][k]:mask[11*i+int(a)]=1
                    for e,r in s['relations'][k].items():mask[11*i+6+int(e[1:])]=int(r['smac_attack_available'])
        self.lib.select_escort(board,mask,(c_int*5)(*cmd),follow,self.variant,out,gain,self.locks)
        self.telemetry={'roles':list(self.locks),'estimated_gain':round(gain.value,2),'changed':[i for i,k in enumerate(out) if k!=cmd[i]]}
        return list(out)
