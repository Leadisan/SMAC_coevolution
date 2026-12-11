"""Controlled assignment of a joint alternative to one or two Zerg units."""
from ctypes import CDLL,POINTER
from swarm_policy import Controller as Joint,I,F,HERE,typ,index,HYDRA,LING,BANE
class Controller:
    needs_base=False
    def __init__(self,name):
        self.inner=Joint('joint_focus');self.name=name;self.clock=0
        self.lib=CDLL(str(HERE/'subsets.so'));self.lib.refine_orders.restype=None
        self.lib.refine_orders.argtypes=[POINTER(F),POINTER(I),POINTER(I),POINTER(I),I,I,I,F,POINTER(I),POINTER(F)]
    def act(self,s,previous):
        proposed,tag=self.inner.act(s,previous)
        if not isinstance(tag,dict) or 'focus' not in tag or proposed==tag['old']:return proposed,tag
        base=tag['old'];live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        if self.name=='part_bane':
            if not any(typ(u)==BANE for u in list(live.values())+list(foes.values())):return base,tag
            return proposed,tag
        if self.name=='part_delayed':
            self.clock+=1
            if self.clock%2:return base,tag
            return proposed,tag
        limit=1 if self.name=='part_one' else 2
        raw=(F*50)();track=(I*5)(*([-1]*5))
        for off,units in [(0,live),(5,foes)]:
            for k,v in units.items():
                i=index(k);x,y=v['position']
                raw[5*(off+i):5*(off+i+1)]=[x,y,v['health'],v['weapon_cooldown_loops'] if off==0 else 0.,{HYDRA:2,LING:1,BANE:3}[typ(v)]]
                if off:track[i]=index(self.inner.targets[k])
        output=(I*5)();diag=(F*2)()
        self.lib.refine_orders(raw,track,(I*5)(*base),(I*5)(*proposed),8,tag['focus'],limit,4.,output,diag)
        return list(output),dict(**tag,subset=int(diag[1]))
