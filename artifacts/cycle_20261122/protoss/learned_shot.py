from public import *
from shot_mode import context,choice,MODES
import importlib.util,json
mods={}
for m in ('fire_choices','shot_clock'):
 spec=importlib.util.spec_from_file_location('cycle_'+m,HERE/(m+'.py'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);mods[m]=module
class TeamPolicy:
    def __init__(self,variant):
        self.models=json.loads((HERE/'shot_models.json').read_text())['trees'];self.children={'base':expanded_switch.TeamPolicy('expanded_switch'),'pair_release':mods['fire_choices'].TeamPolicy('pair_release'),'protected_shot':mods['fire_choices'].TeamPolicy('protected_shot'),'rare_retap':mods['shot_clock'].TeamPolicy('rare_retap')};self.selected=None;self.initial=None
    def act(self,payload,base):
        if self.selected is not None:
            obj=self.children[self.selected];c=obj.act(payload,base);self.telemetry={'chosen':self.selected};return c
        row=to_row(payload)
        if self.initial is None:self.initial=dict(row['allies'])
        arms={a:b.act(payload,base) for a,b in self.children.items()};diff=[a for a in MODES[1:] if arms[a]!=arms['base']];self.telemetry={}
        if not diff:return arms['base']
        f=context(self.initial,row,diff,{a:self.children[a].telemetry for a in diff});self.selected=choice(self.models,f);self.telemetry=dict(chosen=self.selected,features=f);return arms[self.selected]
