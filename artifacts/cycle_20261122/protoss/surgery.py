from public import *
import importlib.util
f=importlib.util.spec_from_file_location('cycle_fire_choices',HERE/'fire_choices.py');fire=importlib.util.module_from_spec(f);f.loader.exec_module(f)
class TeamPolicy:
    def __init__(self,variant):self.once=variant=='solo_first_shot';self.base=expanded_switch.TeamPolicy('expanded_switch');self.alt=fire.TeamPolicy('protected_shot');self.seen=False
    def act(self,payload,base_actions):
        if self.seen and self.once:return self.base.act(payload,base_actions)
        b=self.base.act(payload,base_actions);c=self.alt.act(payload,base_actions);self.telemetry={}
        if self.seen or b==c:return c
        self.seen=True;self.telemetry=self.alt.telemetry;return c if self.once else b
