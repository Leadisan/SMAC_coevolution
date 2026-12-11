"""GLM r001: isolated ally (>4 SC2 units) approaches nearest teammate; others wait."""
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tactics_v1 import TeamPolicy as Original, game, ready_coverage


class TeamPolicy(Original):
    def __init__(self, variant):
        assert variant=='glm_gather'
        super().__init__('hold')

    def deploy(self,state,actors,foes,actions):
        if self.phase=='done':
            return
        reason=('contact' if any(len(ready_coverage(state,actors,e))>=2 for e in foes) else
                'exposed' if any(game.incoming(state,a) for a in actors) else
                'deadline' if self.age>10 else None)
        if reason:
            self.phase='done'
            self.telemetry.update(phase='release',why=reason)
            return
        movers=[]
        for a,u in actors.items():
            others=[(math.dist(u['position'],v['position']),b) for b,v in actors.items() if b!=a]
            if not others:
                continue
            gap,nearest=min(others)
            act=1
            if gap>4:
                act,_=game.move_toward(state,a,actors[nearest]['position'],actions[game.index(a)])
            actions[game.index(a)]=act
            if act!=1:
                movers.append(a)
        self.telemetry.update(phase='gather' if movers else 'wait',movers=movers)
