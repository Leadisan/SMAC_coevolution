"""Public composition gate and conditional control of the Colossus ready window."""
from pathlib import Path
import math,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import archive_tree,stance
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.arch=archive_tree.TeamPolicy('archive');self.original=stance.giant.Incumbent()
        self.comp=None;self.telemetry={};self.last={}
    def act(self,payload,base):
        s=payload['state']
        if self.comp is None:
            self.comp=archive_tree.features([(v['unit_type_id'],v['position']) for v in s['allies'].values() if v['alive']])
        if self.variant=='partition' and self.comp['giants']:
            before=self.original.act(payload,base)
        elif self.variant=='limited' and self.comp['diameter']<=6 and self.comp['giants']:
            before=self.original.act(payload,base)
        else:before=self.arch.act(payload,base)
        out=stance.choose(s,before,'anchor',self.last)
        self.last={e:u['position'] for e,u in s['visible_enemies'].items()}
        self.telemetry=dict(variant=self.variant,changed=out!=before)
        return out
