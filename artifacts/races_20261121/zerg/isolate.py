"""Group assignment around a visible small flank while preserving immediate fire on the exposed ally."""
from candidate import *
from intercept import Policy as Screen
def clusters(en):
    groups=[]
    for e,v in en.items():
        ix=[i for i,g in enumerate(groups) if any(dist(xy(v),xy(en[z]))<5.5 for z in g)]
        groups=[g for i,g in enumerate(groups) if i not in ix]+[{e}.union(*(groups[i] for i in ix))]
    return groups
class Policy:
    needs_base=False
    def __init__(self,arm):self.base=Screen('screen_snipe');self.arm=arm;self.compact=None;self.focus=None;self.left=0
    def act(self,s,old):
        out,log=self.base.act(s,old);live={a:v for a,v in s['allies'].items() if v['alive']};en=s['visible_enemies'];r=s['relations']
        if self.compact is None:self.compact=max(dist(xy(v),xy(w)) for v in live.values() for w in live.values())<=6
        if not self.compact or len(live)<3 or 'bane_screen' in log:return out,log
        groups=clusters(en)
        if len(groups)<2:return out,log
        scored=[]
        for g in groups:
            if len(g)>2:continue
            for e in g:
                f=en[e];q=xy(f);arr=[]
                for a,v in live.items():
                    k=typ(v);speed=1.48 if k==LING else 1.25 if k==BANE else 1.13;d=max(0,r[a][e]['distance']-(5.85 if k==HYDRA else 1.0));arr.append((d/speed,a))
                arr.sort();rank=arr[0][0]+1.3*arr[1][0]+.5*arr[2][0]+f['health']/22+2.8*(len(g)-1)
                if e==self.focus and self.left>0:rank-=3.
                if typ(f)==BANE and sum(typ(live[a])==HYDRA for t,a in arr[:2])<2:rank+=6.
                if arr[1][0]<=3.8:scored.append((rank,e,arr))
        if not scored:return out,log
        score,e,arr=min(scored);f=en[e]
        if self.focus!=e:self.focus=e;self.left=5
        self.left-=1;team=arr[:2 if f['health']<45 else 3];changes=[]
        for arrival,a in team:
            v=live[a];j=index(a);rj=r[a];k=typ(v);orig=out[j]
            if k==BANE or orig>=6 and en.get('e'+str(orig-6),{}).get('health',1000)<=(12 if k==HYDRA else 5):continue
            if rj[e]['smac_attack_available']:new=attack(e)
            elif self.arm=='isolate_cover' or orig>=6 and v['weapon_cooldown_loops']<7:continue
            elif k==HYDRA and rj[e]['in_weapon_range'] is True:new=1
            else:new=toward(s,a,xy(f))
            if new!=orig:out[j]=new;changes.append([a,orig,new])
        if changes:log['weak_flank']=[sorted(next(g for g in groups if e in g)),e,changes]
        return out,log
