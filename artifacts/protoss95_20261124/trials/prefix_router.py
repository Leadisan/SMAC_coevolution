"""Keep all skills that still agree with the native joint command actually issued."""
from collections import defaultdict
from decision import HERE, child, slim, read
from dispatch import features,chosen_value

def context(own,foes,reference,alternate,step,depth,reference_group,alternate_group,universe):
    f=features(own,foes,reference,alternate,step)
    f.update(trie_depth=depth,ref_size=len(reference_group),alternative_size=len(alternate_group))
    for a in universe:
        f['reference_'+a]=int(a in reference_group);f['alternative_'+a]=int(a in alternate_group)
    return f

def select(records,model):
    scored=[(chosen_value(model['tree'],f,model['risk']),-index,index) for index,f in enumerate(records) if index]
    if not scored:return 0
    value,_,index=max(scored)
    return index if value>model['threshold'] else 0

class TeamPolicy:
    def __init__(self,variant):
        self.model=read(HERE/'models'/(variant+'.json'));self.universe=self.model['order']
        self.active={name:child(name) for name in self.universe}
        self.depth=0;self.step=0;self.telemetry={}
    def act(self,payload,base):
        self.step+=1
        if len(self.active)==1:return next(iter(self.active.values())).act(payload,base)
        commands=defaultdict(list)
        for a,policy in self.active.items():commands[tuple(policy.act(payload,base.copy()))].append(a)
        if len(commands)==1:
            self.telemetry={};return list(next(iter(commands)))
        row=payload['state'];own=slim(row['allies']);foes=slim(row['visible_enemies'])
        cmds=list(commands);ref=cmds[0]
        comparators=[None]+[context(own,foes,ref,z,self.step,self.depth,commands[ref],commands[z],self.universe) for z in cmds[1:]]
        selected=select(comparators,self.model);keep=commands[cmds[selected]]
        self.active={a:self.active[a] for a in keep}
        self.telemetry={'step':self.step,'depth':self.depth,'offered':[commands[c] for c in cmds],'selected':keep,'change':selected!=0}
        self.depth+=1
        return list(cmds[selected])
