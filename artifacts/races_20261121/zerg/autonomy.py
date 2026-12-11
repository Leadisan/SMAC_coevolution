"""Native diagonal acquisition for a unit already instructed to approach that visible target."""
from candidate import *
from forecast import Policy as Forecast
class Policy:
    needs_base=False
    def __init__(self,arm):self.arm=arm;self.base=Forecast('forecast')
    def act(self,s,old):
        out,log=self.base.act(s,old);changed=[];en=s['visible_enemies']
        if not en:return out,log
        for a,u in s['allies'].items():
            if not u['alive'] or typ(u)==BANE or self.arm=='auto_ling' and typ(u)!=LING:continue
            j=index(a);act=out[j]
            if act not in (2,3,4,5):continue
            rs=s['relations'][a];e=min(rs,key=lambda k:rs[k]['distance']);r=rs[e];d=r['distance'];f=en[e]
            if r['smac_attack_available'] or any(rr['smac_attack_available'] for rr in rs.values()):continue
            if typ(f)==BANE and typ(u)==LING:continue
            if d>(4.15 if typ(u)==LING else 7.5):continue
            q=dirs(s,a)[act]
            if dist(q,xy(f))>=d-.28:continue
            out[j]=1;changed.append([a,e,round(d,2),act])
        if changed:log['native_approach']=changed
        return out,log
