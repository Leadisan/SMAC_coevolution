"""One four-decision option may intervene; target and roles remain bound, then always return to incumbent."""
from macros import *
import numpy as np
class Gate:
    needs_base=False
    def __init__(self,name):
        _,self.mode,seed=name.split('_');self.base=Old('forecast');self.life=0;self.done=False;self.role=None;self.step=0
        self.model=json.loads((Path(__file__).parent/f'macro_route_{seed}.json').read_text())
    def act(self,s,old):
        out,log=self.base.act(s,None);self.step+=1;en=s['visible_enemies'];aa={a:v for a,v in s['allies'].items() if v['alive']}
        if self.done or not en:return out,log
        if not self.life:
            if self.mode=='small' and len(aa)>3:return out,log
            x=encode(s);c=[]
            for n in NAMES:
                roles=bind(s,n)
                if roles is None:continue
                branch=self.model['rules'].get(n)
                if not branch:continue
                votes=[]
                for tree in branch:
                    i=0
                    while isinstance(tree[i],list):
                        f,t,l,r=tree[i];i=l if x[f]<=t else r
                    votes.append(tree[i])
                mu=float(np.mean(votes));sigma=float(np.std(votes));score=mu-(.7 if self.mode=='safe' else .35)*sigma
                if score>(.08 if self.mode=='safe' else .045):c.append((score,n,roles))
            if not c:return out,log
            _,self.cur,self.role=max(c,key=lambda v:v[0]);self.life=4
        changed,valid=perform(s,out,self.cur,self.role,4-self.life);self.life-=1
        if not valid or self.life==0:self.done=True
        return changed,dict(macro=self.cur,roles=self.role,remaining=self.life,proposal=out)
