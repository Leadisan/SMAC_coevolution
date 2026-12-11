"""Use incumbent risk to time an intervention; current-frame victory predictions alone never qualify an upgrade."""
from baseline_outlook import HERE,Outlook,frame,np,tree_prob
from swarm_policy import Controller as Joint
from world_policy import Controller as World
from relief import Controller as Relief
import json
class Controller:
    needs_base=False
    def __init__(self,name):
        self.mode=name.removeprefix('outlook_');self.features=Outlook()
        self.model=json.loads((HERE/'outlook_frozen.json').read_bytes())['models']
        self.plan=Joint('joint_focus');self.held=False
        self.local=World('world_end') if self.mode=='local' else (Relief('relief_commit') if self.mode=='cover' else None)
    def act(self,s,_):
        cand,info=self.plan.act(s,None);base=info.get('old',cand) if isinstance(info,dict) else cand
        if self.local:cand,info2=self.local.act(s,None)
        f=self.features.observe(frame(s['allies'],s['visible_enemies']))
        if cand==base:return base,info
        if self.held and self.mode=='persist':return cand,info
        score=[sum(tree_prob(t,f) for t in model)/len(model) for model in self.model]
        threshold=.50 if self.mode in ('mid','local','cover') else .32
        change=max(score)<threshold
        if change:self.held=True
        return (cand if change else base),dict(old=base,confidence=[round(p,3) for p in score],candidate=cand,allowed=change,previous=self.mode)
