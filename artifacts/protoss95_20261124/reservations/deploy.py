"""Keep an account of allied ranged shots released but not yet reflected in public enemy shields."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;H=HERE.parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(H/'preference'))
from flight import hp,volley,released,assignment,estimate_key
feature_spec=spec_from_file_location('ledger_public_encoder',H/'preference/features.py')
encoder=module_from_spec(feature_spec);feature_spec.loader.exec_module(encoder)
observe=encoder.observe
spec=spec_from_file_location('public_enemy_timing_l',H/'trials/clock/policy.py')
clock=module_from_spec(spec);spec.loader.exec_module(clock)
class TeamPolicy:
    def __init__(self,variant):
        self.base=clock.TeamPolicy('shot_history_safe');self.variant=variant
        self.bins=json.loads((HERE/'weights.json').read_text())['bins']
        self.prev=None;self.telemetry={}
    def act(self,payload,base):
        s=payload['state'];old=self.base.act(payload,base);cmd=list(old);f=observe(s);f['actions']=cmd
        vs=f['visible_enemies'];us=f['allies'];p=self.prev;self.prev=f;ledger={t:0 for t in vs}
        self.telemetry={'change':[]}
        if p is None or len(vs)<2:return cmd
        for a in released(p,f):
            u=p['allies'][a];target,mode=assignment(p,a)
            if u[0]==73 or target not in vs:continue
            if self.variant=='ledger_explicit' and mode!='explicit':continue
            v=p['visible_enemies'][target]
            if hp(v)-hp(vs[target])>2:continue
            stats=self.bins.get(estimate_key(u[0],mode),{})
            if stats.get('opportunities',0)<12 or stats['prob']<.60:continue
            ledger[target]+=stats['prob']*volley(u,v)
        if max(ledger.values(),default=0)==0:return cmd
        self.telemetry['in_flight']={k:round(v,2) for k,v in ledger.items() if v}
        # Only redirect a shooter already assigned a target on which the release is redundant.
        for a,u in sorted(us.items(),key=lambda p:(p[1][4],p[0])):
            i=int(a[1:]);t='e'+str(cmd[i]-6)
            if t not in vs or u[4]>8:continue
            def can(e):
                r=s['relations'][a].get(e,{})
                return r.get('smac_attack_available') and r.get('in_weapon_range')
            if not can(t):continue
            if ledger[t]>=hp(vs[t])+.5:
                targets=[e for e in vs if e!=t and can(e) and ledger[e]<hp(vs[e])]
                if targets:
                    def quality(e):
                        v=vs[e];dam=volley(u,v);remain=max(1.,hp(v)-ledger[e])
                        return (float(remain<=dam),min(dam,remain)/max(1.,remain),
                                sum(row.get('in_enemy_weapon_range')==True for key in us if (row:=s['relations'][key].get(e,{}))),e)
                    e=max(targets,key=quality);cmd[i]=6+int(e[1:]);self.telemetry['change'].append([a,t,e]);t=e
            if self.variant=='ledger_team':
                ledger[t]+=(.86 if u[0]==74 else .72)*volley(u,vs[t])
        return cmd
