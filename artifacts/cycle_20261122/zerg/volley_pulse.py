"""Limit a learned simultaneous volley to its first opportunity (or four decisions), then resume the old policy."""
from salvo import Salvo
from forecast import Policy as Old
from macros import encode
from candidate import *
import numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parent
def _f(s,orig,prop,log):
    aa=s['allies'];ee=s['visible_enemies'];r=s['relations']
    xs=[f'u{i}' for i,(a,b) in enumerate(zip(orig,prop)) if a!=b];rows=[]
    for a in xs:
        u=aa[a];k=typ(u);j=index(a);p=xy(u);now=orig[j];new=prop[j];e='e'+str(new-6) if new>=6 else min(ee,key=lambda e:dist(p,xy(ee[e])));w=ee[e]
        rows.append([int(k==HYDRA),int(k==LING),u['health']/u['max_health'],u['weapon_cooldown_loops']/10,int(now>=6),int(new>=6),int(new==1),r[a][e]['distance']/6,int(typ(w)==BANE),w['health']/90,sum(v['in_enemy_weapon_range'] is True for v in r[a].values()),sum(r[b][e]['smac_attack_available'] for b in aa if aa[b]['alive'] and a!=b)])
    return encode(s)+np.mean(rows,axis=0).tolist()+[len(rows),log.get('score_gain',0)/15]
class Pulse:
    needs_base=False
    def __init__(self,name):
        _,self.form,seed=name.split('_');self.base=Old('forecast');self.cand=Salvo('salvo_edge_17');self.gate=None;self.used=False;self.life=0
        if self.form not in ('one','four','oncekill'):
            self.gate=json.loads((D/f'volley_router_{seed}.json').read_text())
    def act(self,s,old):
        origin,ol=self.base.act(s,None);prop,pl=self.cand.act(s,None)
        if self.used:return origin,ol
        if self.life:
            self.life-=1
            if self.life==0:self.used=True
            return prop,pl
        if origin==prop:return origin,ol
        if self.form=='one':n=1
        elif self.form=='four':n=4
        elif self.form=='oncekill':
            changed=[f'u{i}' for i,(x,y) in enumerate(zip(origin,prop)) if x!=y]
            if not all(prop[index(a)]>=6 and s['visible_enemies']['e'+str(prop[index(a)]-6)]['health']<=36 for a in changed):return origin,ol
            n=1
        else:
            f=_f(s,origin,prop,pl);vals={}
            for k,trees in self.gate['models'].items():
                votes=[]
                for tree in trees:
                    i=0
                    while isinstance(tree[i],list):
                        j,t,l,r=tree[i];i=l if f[j]<=t else r
                    votes.append(tree[i])
                vals[int(k)]=np.mean(votes)-.4*np.std(votes)
            n=max(vals,key=vals.get)
            if vals[n]<.035:return origin,ol
        self.life=n-1;self.used=self.life==0
        return prop,pl
