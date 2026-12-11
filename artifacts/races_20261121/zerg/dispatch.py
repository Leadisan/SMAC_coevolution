from math import dist
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent

def traits(allies,enemies):
    ps=[u[1] for u in allies.values()]; types=[u[0] for u in allies.values()]
    gaps=[dist(x,y) for i,x in enumerate(ps) for y in ps[:i]]
    count=len(enemies); sep=min((dist(x,u[1]) for x in ps for u in enemies.values()),default=20)
    return {'spread':max(gaps,default=0),'bane':types.count(9),'hydra':types.count(107),'visible':count,'nearest':sep,'ysize':max(x[1] for x in ps)-min(x[1] for x in ps)}
def arm_for(tree,features):
    while isinstance(tree,dict):tree=tree['yes'] if features[tree['feature']]<=tree['at'] else tree['no']
    return tree
class Router:
    needs_base=False
    def __init__(self,arm):
        self.rules=json.loads((HERE/(arm+'.json')).read_text())['tree']; self.skill=None;self.active=None
    def act(self,state,orders):
        from policy import make_policy
        if self.skill is None:
            def st(units):return {k:[u['unit_type_id'],u['position']] for k,u in units.items() if u.get('alive',True)}
            self.active=arm_for(self.rules,traits(st(state['allies']),st(state['visible_enemies'])))
            self.skill=make_policy(self.active)
            assert not self.skill.needs_base
        actions,tags=self.skill.act(state,orders)
        return actions,{'subpolicy':self.active,'actors':tags}
