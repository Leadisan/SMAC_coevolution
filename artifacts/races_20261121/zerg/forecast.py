"""Roll action alternatives against public-observation approximations, keeping SMAC action masks."""
from ctypes import CDLL,c_double,c_int,POINTER,byref
from pathlib import Path
from candidate import *
from dispatch import Router
from coord import Policy as Belief
CONFIG={'forecast':(4,1,2,6,0),'forecast2':(7,2,2,4,0),'volley':(5,2,2,3,1),'duelplan':(5,2,2,2,0),'forecast3':(8,3,2,1.5,0)}
HERE=Path(__file__).resolve().parent
NATIVE=CDLL(str(HERE/'lookahead.so'));NATIVE.select_orders.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),POINTER(c_int),POINTER(c_double),c_int,c_int,c_int,c_double,c_int]
class Policy:
    needs_base=False
    def __init__(self,arm):self.name=arm;self.conf=CONFIG[arm];self.base=Router('tree1');self.targets={};self.prev={}
    def act(self,state,orders):
        base,log=self.base.act(state,orders);live={a:u for a,u in state['allies'].items() if u['alive']};foes=state['visible_enemies']
        if not foes or self.name=='duelplan' and len(live)>3 or not any(state['relations'][a][e]['distance']<7.2 for a in live for e in foes):return base,log
        Belief.targets_now(self,live,foes)
        raw=(c_double*50)();masks=(c_int*55)();inp=(c_int*5)(*base);out=(c_int*5)();tg=(c_int*5)(*([-1]*5));gain=c_double()
        for side,units in ((0,live),(5,foes)):
            for k,u in units.items():
                i=side+index(k);q=u['position'];raw[5*i:5*i+5]=[q[0],q[1],u['health'],u.get('weapon_cooldown_loops',0),{LING:1,HYDRA:2,BANE:3}[typ(u)]]
                if side:tg[index(k)]=index(self.targets[k])
                else:
                    acts=[1,*[int(j) for j in state['movement_candidates'][k]],*[6+index(e) for e,r in state['relations'][k].items() if r['smac_attack_available']]]
                    for a in acts:masks[i*11+a]=1
        NATIVE.select_orders(raw,masks,inp,tg,out,byref(gain),*self.conf)
        log.update(predicted_gain=round(gain.value,2),forecast_changes=sum(a!=b for a,b in zip(base,out)))
        return list(out),log
