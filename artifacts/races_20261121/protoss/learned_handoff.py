"""Once per game, commit or veto one real alternate unit command using the fitted rule."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from micro import previous
from handoff_features import geometry,accept
import fan,pathing
sys.path.insert(0,str(HERE.parents[1]/'curriculum_20261120/group'))
from group_policy import to_row
class TeamPolicy:
    def __init__(self,variant):
        self.model=json.loads((HERE/'handoff_model.json').read_text())['selection'];self.base=previous.TeamPolicy();self.evaluated=False
        identifier=self.model['arm'];self.alt=None if identifier is None else (fan if identifier=='one_fan' else pathing).TeamPolicy(identifier.removeprefix('one_'))
    def act(self,payload,base_actions):
        original=self.base.act(payload,base_actions);self.telemetry={}
        if self.evaluated or self.alt is None:return original
        alt=self.alt.act(payload,base_actions)
        if original==alt:return original
        self.evaluated=True;i=next(j for j in range(5) if original[j]!=alt[j]);a='u'+str(i)
        row=to_row(payload);f=geometry(row,a,original[i],alt[i]);passed=accept(self.model['rule'],f)
        self.telemetry=dict(actor=a,features=f,permit=passed,original=original[i],alternative=alt[i])
        if passed:original[i]=alt[i]
        return original
