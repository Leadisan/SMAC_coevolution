"""A single, prespecified assignment substitution, followed by the same historical deployment."""
import json,os
from join_line import TeamPolicy as Base
from policy1 import idx
class Branch:
    swap_role=False
    swap_enemy=False
    def __init__(self):
        self.base=Base();self.step=0;self.case=json.loads(os.environ['TERRAN_BIND_CASE'])
    def act(self,state,default):
        self.step+=1
        out,mode=self.base.act(state,default)
        r=self.case
        if self.step!=r['step']:return out,mode
        assert out==r['orders'],(out,r['orders'])
        owner,alt=r['owner'],r['alternative_owner']
        a,b=(alt,owner) if self.swap_role else (owner,alt)
        t=r['new_target'] if self.swap_enemy else r['old_target']
        candidate=out.copy();candidate[idx(a)]=6+int(t[1:]);candidate[idx(b)]=r['background']
        assert state['relations'][a][t]['smac_attack_available']
        return candidate,'single_assignment_'+a+'_'+t+'_background_'+b
