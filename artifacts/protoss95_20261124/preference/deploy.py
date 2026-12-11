"""Compare joint orders at the current public state using learned paired-game preferences."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import json,sys
HERE=Path(__file__).resolve().parent
H=HERE.parent
def load_file(key,p):
    spec=spec_from_file_location(key,p);mod=module_from_spec(spec);spec.loader.exec_module(mod);return mod
feature=load_file('rank_public',HERE/'features.py')
policy=load_file('rank_four',H/'skills'/'policy.py')
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=policy.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.forward=policy.Option('forward_model')
        self.theta=json.loads((HERE/'weights.json').read_text())['weights']
        self.telemetry={}
    def act(self,payload,base):
        old=self.base.act(payload,base);s=payload['state']
        ref=self.forward.act(s,old)
        if not s['visible_enemies']:return ref
        frame=feature.observe(s)
        def score(a):return sum(x*y for x,y in zip(feature.features(frame,a),self.theta))
        direct=tuple(ref);original=tuple(old);start=score(direct)
        candidates={original:0.03}
        if self.variant=='rank_actors' and direct!=original:
            for i,(a,b) in enumerate(zip(old,ref)):
                if a!=b:
                    plan=list(ref);plan[i]=a;candidates[tuple(plan)]=.05
        elif self.variant=='rank_focus' and (len(frame['allies'])<=3 or len(frame['visible_enemies'])>=2):
            for enemy in frame['visible_enemies']:
                cmd=6+int(enemy[1:]);members=[int(k[1:]) for k,u in frame['allies'].items() if
                     s['relations'][k][enemy]['smac_attack_available'] and u[4]<=8]
                joint=list(ref)
                for i in members:
                    if joint[i]==cmd:continue
                    joint[i]=cmd
                    subset=list(ref);subset[i]=cmd;candidates[tuple(subset)]=.25
                if len(members)>=2:candidates[tuple(joint)]=.35
        best=direct;adv=0.
        for a,margin in candidates.items():
            if a==direct:continue
            change=score(a)-start-margin
            if change>adv:best=a;adv=change
        self.telemetry={'evaluator':self.variant,'accepted':best!=direct,'advantage':round(adv,4)}
        return list(best)
