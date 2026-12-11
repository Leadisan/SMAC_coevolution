"""Frozen survivor-specific action-value networks, reversible one-actor change under a strong baseline."""
from value import feats,index
from candidate import *
from intercept import Policy as Incumbent
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
def features(rows,unit,action,orders):
    t,al,en=rows;i=index(unit);base=feats(rows,unit,action);target='e'+str(action-6) if action>=6 else None
    other=[(a,v,orders[index(a)]) for a,v in al.items() if a!=unit];vs=[v[2] for v in en.values()]
    shared=[v for a,v,act in other if act==action and target];support=sum((12 if v[0]==HYDRA else 5 if v[0]==LING else 35) for v in shared if v[3]<=8)
    additional=[len(shared),support,sum(1 for a,v,k in other if k>=6),sum(1 for a,v,k in other if k in (2,3,4,5)),min(vs,default=0),
        en[target][2]-support if target in en else 0,min((dist(al[unit][1],v[1]) for a,v,k in other),default=0)]
    return base+additional
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.n=int(arm[-1]);self.base=Incumbent('screen_snipe')
        self.data=np.load(HERE/f'local_net_{self.n}.npz');self.t=0
    def act(self,s,old):
        original,log=self.base.act(s,old);self.t+=1;sl=lambda v:[typ(v),xy(v),v['health'],v.get('weapon_cooldown_loops')]
        al={a:sl(v) for a,v in s['allies'].items() if v['alive']};en={e:sl(v) for e,v in s['visible_enemies'].items()}
        if len(al)!=self.n or not en or 'bane_screen' in log:return original,log
        ds=[];js=[];bas={};rows=(self.t-1,al,en)
        for a in al:
            j=index(a);r=s['relations'][a];opts=[1,*[int(k) for k in s['movement_candidates'][a]],*[attack(e) for e,x in r.items() if x['smac_attack_available']]]
            for k in opts:
                if original[j]==k:bas[j]=len(ds)
                ds.append(features(rows,a,k,original));js.append((j,k))
        net=self.data;x=np.clip((np.asarray(ds)-net['mu'])/net['sd'],-5,5)
        for l in range(3):
            x=x@net[f'w{l}']+net[f'b{l}']
            if l<2:x=np.maximum(0,x)
        scores=x.ravel();changes=[(v-scores[bas[j]],j,k) for v,(j,k) in zip(scores,js)]
        quality,j,k=max(changes)
        if quality>(.12 if self.n<3 else .16):original[j]=k;log['local_net']=[self.n,j,k,round(float(quality),3)]
        return original,log
