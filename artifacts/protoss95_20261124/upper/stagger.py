"""GLM round 3. A bound Stalker pair fires at contact; a third unit may delay or shoot."""
from pathlib import Path
import importlib.util,math,sys
H=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('pair_guard',H/'skills/action_gate.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
sys.path.insert(0,str(H/'upper'));import controller as g
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.inc=guard.TeamPolicy('guarded_model');self.wide=None;self.pending=None
        self.telemetry={}
    def act(self,payload,base):
        s=payload['state'];cmd=self.inc.act(payload,base);orig=list(cmd);self.telemetry={}
        if self.variant=='stagger_control':return cmd
        live={k:v for k,v in s['allies'].items() if v['alive']};ss={k:u for k,u in live.items() if u['unit_type_id']==74}
        if self.wide is None:self.wide=max(math.dist(u['position'],v['position']) for u in live.values() for v in live.values())>12.
        if not self.wide or len(ss)<4:return cmd
        foes=s['visible_enemies']
        if self.pending is not None:
            a,t=self.pending;self.pending=None
            if a in ss and t in foes and s['relations'][a][t]['smac_attack_available']:
                cmd[g.index(a)]=g.shot(t);self.telemetry={'release':[a,t],'changed':orig!=cmd};return cmd
        options=[]
        for t,v in foes.items():
            ready=[a for a,u in ss.items() if u['weapon_cooldown_loops']<=8 and g.tools.legal_shot(s,a,t)]
            if len(ready)<2:continue
            ready.sort(key=lambda a:(ss[a]['weapon_cooldown_loops'],g.distance(ss[a]['position'],v['position']),a))
            p,q=ready[:2]
            options.append((max(g.distance(ss[a]['position'],v['position']) for a in (p,q)),g.hp(v),t,ready))
        if not options:return cmd
        _,_,t,ready=min(options);target=foes[t]
        for a in ready[:2]:cmd[g.index(a)]=g.shot(t)
        withheld=None
        if len(ready)>2:
            a=ready[2]
            if self.variant=='stagger_hold':
                cmd[g.index(a)]=1;self.pending=(a,t);withheld=a
            else:cmd[g.index(a)]=g.shot(t)
        for a,u in ss.items():
            if u['weapon_cooldown_loops']<=8:continue
            if self.variant=='stagger_contact' and s['relations'][a][t]['in_weapon_range']:continue
            cmd[g.index(a)]=g.toward(s,a,target['position'],cmd[g.index(a)])
        self.telemetry={'pair':ready[:2],'target':t,'withheld':withheld,'changed':[i for i in range(5) if cmd[i]!=orig[i]]}
        return cmd
