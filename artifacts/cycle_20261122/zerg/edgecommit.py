"""A native range-edge opening identified by the freshly restored Hydralisk-vs-Hydralisk cases."""
from locking import *
class EdgeCommit:
    needs_base=False
    def __init__(self,name):
        self.name=name.split('_')[1];self.base=Old('forecast');self.used=set();self.pulse=None;self.t=0;self.release_at=-100
    def act(self,s,old):
        base,log=self.base.act(s,None);self.t+=1
        if self.pulse is not None:
            if not self.pulse.ended and self.pulse.t<self.pulse.limit:return self.pulse.intervene(s,base,log)
            self.pulse=None;self.release_at=self.t
        if self.used and self.name=='once' or len(self.used)>=2 or self.t-self.release_at<4:return base,log
        aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies']
        if not 1<=len(aa)<=3 or not ee:return base,log
        roles=bind(s,'release')
        if roles is None:return base,log
        a,_,e=roles;u=aa[a];w=ee[e];rr=s['relations'][a][e]
        if typ(w)!=HYDRA or u['weapon_cooldown_loops']>8 or rr['smac_attack_available'] or rr['in_weapon_range'] is not True or (a,e) in self.used:return base,log
        self.used.add((a,e));self.pulse=DurationPulse(self.base,roles,4);return self.pulse.intervene(s,base,log)
