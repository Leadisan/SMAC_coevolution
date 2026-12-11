"""Three real scenario-bootstrap fits vote once on starting the full team option."""
import json,math
from pathlib import Path
from join_line import TeamPolicy as Baseline
from first_contact import TeamPolicy as Ground
from medical_contact import TeamPolicy as Medical
from contact_predicate import allows
RADIUS={48:.375,51:.5625,54:.75}
class TeamPolicy:
    def __init__(self):
        self.models=json.loads(Path(__file__).with_suffix('.json').read_text())['models'];self.base=Baseline();self.alt=None;self.med=False;self.chosen=None;self.t=0
    def act(self,s,d):
        self.t+=1
        if self.chosen:return self.chosen.act(s,d)
        if self.alt is None:
            self.med=any(u['alive'] and u['unit_type_id']==54 for u in s['allies'].values());self.alt=Medical() if self.med else Ground()
        a,mode=self.base.act(s,d.copy());b,bmode=self.alt.act(s,d.copy())
        if a==b:return a,mode
        assert bmode.startswith('first_contact_cover_'),bmode
        actor=bmode.removeprefix('first_contact_cover_');u=s['allies'][actor];f={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54};legal=any(s['relations'][actor][e]['smac_attack_available'] for e in f)
        n=sum(math.dist(u['position'],v['position'])<=(5 if v['unit_type_id']==48 else 6)+RADIUS[u['unit_type_id']]+RADIUS[v['unit_type_id']]+.45 for v in f.values());z=(self.t,u['weapon_cooldown_loops'],legal,n)
        yes=sum(allows(q[str(int(self.med))],*z) for q in self.models.values())>=2
        self.chosen=self.alt if yes else self.base
        return (b,'learned_start_'+actor) if yes else (a,'learned_keep_'+actor)
