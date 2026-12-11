"""Replay one nominated fixed helper, advance the same guarded skill, and vary only two role IDs."""
from pathlib import Path
import json,importlib.util
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('matched_bound_protoss',HERE/'policy.py')
policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
class TeamPolicy:
    def __init__(self,variant):
        _,scene,front,target=variant.split('_')
        case=next(c for c in json.loads((HERE/'binding_cases.json').read_text()) if c['i']==int(scene))
        self.case=case;self.front=case['fronts'][int(front)];self.target=case['targets'][int(target)];self.helper=case['helper']
        self.base=policy.giant_cover_switch.TeamPolicy('giant_cover_switch');self.skill=policy.Handoff(True)
    def act(self,payload,base):
        original=self.base.act(payload,base);self.telemetry={};row=policy.to_row(payload)
        s=row['step'];at=self.case['step']
        if s<at:return original
        if s>at and not self.skill.slot:return original
        if s==at:
            us=row['allies'];foes=row['visible_enemies'];ii=int(self.front[1:]);k=6+int(self.target[1:])
            self.telemetry['binding']=dict(front=self.front,helper=self.helper,target=self.target,lead_points=original[ii]==k,lead_can_fire=bool(row['masks'][ii][k] and policy.feat.gap(us[self.front],foes[self.target])<=.001),helper_can_approach=policy.approach(row,self.helper,self.front,self.target,True) is not None)
            keep=policy.lead_candidates
            try:
                policy.lead_candidates=lambda *args:[(1.,self.front,self.helper,self.target)]
                revised,meta=self.skill.apply(row,original)
            finally:policy.lead_candidates=keep
        else:revised,meta=self.skill.apply(row,original)
        if meta:self.telemetry['handoff']=meta
        return revised
