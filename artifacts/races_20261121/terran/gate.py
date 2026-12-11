from importlib import import_module
from pathlib import Path
import json,math
class TeamPolicy:
    def __init__(self):
        self.inner=None
    def act(self,s,base):
        if self.inner is None:
            units=[u for u in s['allies'].values() if u['alive']]
            d=max(math.dist(a['position'],b['position']) for a in units for b in units)
            f=dict(med=sum(x['unit_type_id']==54 for x in units),marauders=sum(x['unit_type_id']==51 for x in units),diameter=d)
            t=json.loads(Path(__file__).with_name('gate_model.json').read_text())['gate']['spread' if d>6 else 'compact']
            if 'feature' in t:t=t['left' if f[t['feature']]<=t['threshold'] else 'right']
            self.arm=t['arm'];self.inner=import_module(self.arm).TeamPolicy()
        a,m=self.inner.act(s,base)
        return a,self.arm+'/'+m
