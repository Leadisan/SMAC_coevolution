"""Model-predictive coordination on visible Zerg units using the game's discrete actions."""
import ctypes as ct
from pathlib import Path
from candidate import HYDRA,LING,BANE,index,typ
from forecast import Policy as Forecast
from coord import Policy as Tracker

HERE=Path(__file__).resolve().parent
C=ct.CDLL(str(HERE/'joint.so'))
I=ct.c_int
F=ct.c_double
C.select_plan.argtypes=[ct.POINTER(F),ct.POINTER(I),ct.POINTER(I),ct.POINTER(I),I,I,F,ct.POINTER(I),ct.POINTER(F)]
C.select_plan.restype=None
CONFIG={
    'joint_focus':(8,1,6.,False),
    'joint_runner':(10,0,8.,False),
    'joint_commit':(13,2,12.,False),
    'joint_end':(10,0,6.,True),
}
class Controller:
    needs_base=False
    def __init__(self,name):
        self.conf=CONFIG[name]
        self.targets={};self.prev={}
        self.base=Forecast('forecast')
    def act(self,s,unused):
        orders,old=self.base.act(s,unused)
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        h,mode,margin,small=self.conf
        if not foes or not live:return orders,old
        Tracker.targets_now(self,live,foes)
        if small and len(live)>3:return orders,old
        if min(r['distance'] for a in live for r in s['relations'][a].values())>8.0:return orders,old
        raw=(F*50)();mask=(I*55)();out=(I*5)();tr=(I*5)(*([-1]*5));info=(F*4)()
        for side,units in [(0,live),(5,foes)]:
            for key,v in units.items():
                i=index(key);x,y=v['position']
                raw[5*(side+i):5*(side+i+1)]=[x,y,v['health'],v['weapon_cooldown_loops'] if not side else 0.,{HYDRA:2,LING:1,BANE:3}[typ(v)]]
                if side:tr[i]=index(self.targets[key]);continue
                for a in [1,*map(int,s['movement_candidates'][key]),*(6+index(e) for e,r in s['relations'][key].items() if r['smac_attack_available'])]:
                    mask[11*i+a]=1
        C.select_plan(raw,mask,tr,(I*5)(*orders),h,mode,margin,out,info)
        return list(out),dict(old=orders,focus=int(info[1]),runner=int(info[2]),style=int(info[3]),gain=round(info[0],2))
