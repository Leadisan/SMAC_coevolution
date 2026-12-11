"""Freeze a four-leaf controller selected on whole games by opening shape and number of Medivacs."""
import json
from pathlib import Path
from importlib import import_module
from policy1 import dist
class TeamPolicy:
    def __init__(self):
        self.policy=None
        self.tree=json.loads(Path(__file__).with_name('champ_model.json').read_text())['leaves']
    def act(self,s,base):
        if self.policy is None:
            units=[v for v in s['allies'].values() if v['alive']]
            diameter=max(dist(a['position'],b['position']) for a in units for b in units)
            key=('spread' if diameter>6 else 'compact')+('_med' if any(u['unit_type_id']==54 for u in units) else '_no_med')
            self.name=self.tree[key]
            self.policy=import_module(self.name).TeamPolicy()
        acts,mode=self.policy.act(s,base)
        return acts,self.name+'/'+mode
