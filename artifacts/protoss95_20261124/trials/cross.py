"""The same learned permission boundary is executable with either frozen lower skill."""
from decision import BASE,HERE,child,opening,read,slim,take
from dispatch import features,proposal
REF='shot_history_safe'
class TeamPolicy:
    def __init__(self,variant):
        name,library=variant.split('-')
        self.plan=read(HERE/'models'/(name+'.json'))
        self.library=library;self.main=child(library);self.raw=child(BASE)
        self.ref=self.main if library==REF else child(REF)
        self.selected=None;self.step=0;self.telemetry={}
    def act(self,payload,base_actions):
        self.step+=1
        if self.selected:return self.selected.act(payload,base_actions)
        st=payload['state'];own=slim(st['allies']);foes=slim(st['visible_enemies'])
        if self.plan['kind']=='all':
            self.selected=self.main
            return self.selected.act(payload,base_actions)
        if self.plan['kind']=='opening':
            permit=take(self.plan['tree'],opening(own,foes))!=BASE
            self.selected=self.main if permit else self.raw
            self.telemetry={'permission':permit,'kind':'opening','library':self.library}
            return self.selected.act(payload,base_actions)
        old=self.raw.act(payload,base_actions.copy())
        ref=self.ref.act(payload,base_actions.copy())
        new=ref if self.library==REF else self.main.act(payload,base_actions.copy())
        if ref==old:return old
        f=features(own,foes,old,ref,self.step)
        permit=proposal(self.plan['trees'],{REF:f},self.plan['risk'],self.plan['threshold']) is not None
        self.selected=self.main if permit else self.raw
        self.telemetry={'permission':permit,'kind':'action','reference':REF,'library':self.library,'step':self.step}
        return new if permit else old
