from candidate import *
from dispatch import Router
class Policy:
    needs_base=False
    def __init__(self,name):self.old=Router('tree1');self.last={};self.hist={};self.name=name
    def act(self,state,orders):
        out,log=self.old.act(state,orders);live={a:u for a,u in state['allies'].items() if u['alive']};foes=state['visible_enemies']
        for a,u in live.items():
            pos=xy(u);i=index(a);h=self.hist.setdefault(a,[])
            if a in self.last:
                previous,act=self.last[a];h.append((act,dist(pos,previous)));h[:]=h[-3:]
            stuck=len(h)==3 and all(2<=act<=5 and d<.48 for act,d in h)
            bleed=any(b!=a and dist(pos,xy(v))<2.6 and v['health_lost_since_previous_decision']>0 for b,v in live.items())
            if stuck and typ(u)==HYDRA and 2<=out[i]<=5 and foes and (self.name=='stall_all' or bleed):
                legal=[e for e in foes if state['relations'][a][e]['smac_attack_available']]
                if self.name=='stall_glm' and legal:
                    foe=min(legal,key=lambda e:(foes[e]['health'],state['relations'][a][e]['distance']))
                    out[i]=attack(foe);log['stalled_step']=[a,'shot',foe];h.clear()
                    self.last[a]=(pos,out[i]);continue
                target=min(foes,key=lambda e:dist(pos,xy(foes[e])));q=xy(foes[target]);wanted=out[i]
                sides=(2,3) if wanted in (4,5) else (4,5)
                options=[(min(dist(v,xy(w)) for b,w in live.items() if b!=a)-.15*dist(q,v),k) for k,v in dirs(state,a).items() if k in sides and len(live)>1]
                if options:
                    out[i]=max(options)[1];log['stalled_step']=[a,wanted,out[i]];h.clear()
            self.last[a]=(pos,out[i])
        return out,log
