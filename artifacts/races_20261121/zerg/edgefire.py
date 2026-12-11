"""Isolate a native weapon window just outside the SMAC Hydralisk attack mask."""
from candidate import *
from forecast import Policy as Forecast
class Policy:
    needs_base=False
    def __init__(self,arm):self.arm=arm;self.base=Forecast('forecast')
    def act(self,s,old):
        orders,log=self.base.act(s,old);hits=[]
        for a,u in s['allies'].items():
            if not u['alive'] or typ(u)!=HYDRA or u['weapon_cooldown_loops']>8:continue
            r=s['relations'][a];foes=s['visible_enemies']
            if not r or any(x['smac_attack_available'] for x in r.values()):continue
            e=min(r,key=lambda v:r[v]['distance'])
            if not r[e]['in_weapon_range'] is True:continue
            # The unit can acquire a target before the next decision; avoid forcing any move out of a Baneling's path.
            if any(typ(foes[f])==BANE and rel['distance']<4.5 for f,rel in r.items()):continue
            j=index(a)
            if self.arm=='edge_advance':act=toward(s,a,xy(foes[e]))
            else:
                if self.arm=='edge_ready' and (u['weapon_cooldown_loops']>3 or typ(foes[e])==BANE):continue
                act=1
            if act!=orders[j]:hits.append([a,e,orders[j],act]);orders[j]=act
        if hits:log['native_edge']=hits
        return orders,log
